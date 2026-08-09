import math

import torch
import torch.nn as nn
from mmdet.models import LOSSES


LOG_2PI = math.log(2 * math.pi)


def compute_timestep_mask(sdc_planning_mask, planning_steps):
    """Return boolean mask [B, T] from planning mask tensor."""
    mask = torch.any(sdc_planning_mask[..., :planning_steps], dim=-1)
    if mask.dim() == 3:
        mask = mask[:, 0]
    return mask


def _planning_xy_target(sdc_planning, planning_steps):
    gt = sdc_planning[..., :planning_steps, :2]
    if gt.dim() == 4:
        gt = gt[:, 0]
    return gt


def masked_ade(traj, gt, mask):
    """Mean L2 over valid timesteps. traj/gt: [B, G, T, 2], mask: [B, T]."""
    err = torch.norm(traj - gt.unsqueeze(1), dim=-1)
    mask_f = mask.float().unsqueeze(1)
    denom = mask_f.sum(dim=-1).clamp_min(1.0)
    return (err * mask_f).sum(dim=-1) / denom


def masked_fde(traj, gt, mask):
    """L2 at last valid timestep per sample."""
    batch_size, num_samples, _, _ = traj.shape
    last_idx = mask.long().sum(dim=-1).clamp_min(1) - 1
    batch_idx = torch.arange(batch_size, device=traj.device)
    last_traj = traj[batch_idx, :, last_idx]
    last_gt = gt[batch_idx, last_idx].unsqueeze(1)
    return torch.norm(last_traj - last_gt, dim=-1)


def trajectory_increments(traj):
    """First difference along time. [B, G, T, 2] -> [B, G, T, 2]."""
    increments = traj.new_zeros(traj.shape)
    increments[:, :, 0] = traj[:, :, 0]
    increments[:, :, 1:] = traj[:, :, 1:] - traj[:, :, :-1]
    return increments


def comfort_penalty(traj):
    """Jerk penalty from trajectory increments."""
    increments = trajectory_increments(traj)
    if increments.shape[2] < 3:
        return traj.new_zeros(traj.shape[:2])
    jerk = increments[:, :, 2:] - 2 * increments[:, :, 1:-1] + increments[:, :, :-2]
    return torch.mean(jerk.pow(2), dim=(-1, -2))


class CollisionRewardHelper(nn.Module):
    """Batched collision overlap penalty using future GT boxes."""

    def __init__(self, delta=0.5):
        super().__init__()
        self.w = 1.85 + delta
        self.h = 4.084 + delta

    @staticmethod
    def inter_bbox(corners_a, corners_b):
        xa1, ya1 = torch.max(corners_a[:, 0]), torch.max(corners_a[:, 1])
        xa2, ya2 = torch.min(corners_a[:, 0]), torch.min(corners_a[:, 1])
        xb1, yb1 = torch.max(corners_b[:, 0]), torch.max(corners_b[:, 1])
        xb2, yb2 = torch.min(corners_b[:, 0]), torch.min(corners_b[:, 1])
        xi1, yi1 = min(xa1, xb1), min(ya1, yb1)
        xi2, yi2 = max(xa2, xb2), max(ya2, yb2)
        intersect = max((xi1 - xi2), corners_a.new_zeros(()).item()) * max(
            (yi1 - yi2), corners_a.new_zeros(()).item())
        return intersect

    def to_corners(self, bbox):
        x, y, w, l, theta = bbox
        corners = torch.tensor(
            [[w / 2, -l / 2], [w / 2, l / 2], [-w / 2, l / 2], [-w / 2, -l / 2]],
            device=x.device,
            dtype=x.dtype,
        )
        rot_mat = torch.stack([
            torch.stack([torch.cos(theta), torch.sin(theta)]),
            torch.stack([-torch.sin(theta), torch.cos(theta)]),
        ])
        center = torch.stack([x, y])[:, None]
        return (rot_mat @ corners.T + center).T

    def forward(self, traj, sdc_planning_gt, future_gt_bbox):
        """traj [B, G, T, 2], returns penalty [B, G]."""
        batch_size, num_samples, planning_steps, _ = traj.shape
        penalty = traj.new_zeros(batch_size, num_samples)
        if future_gt_bbox is None:
            return penalty

        n_futures = min(planning_steps, len(future_gt_bbox) - 1)
        for t in range(n_futures):
            gt_boxes = future_gt_bbox[t + 1]
            if gt_boxes is None or len(gt_boxes.tensor) == 0:
                continue
            gt_corners = gt_boxes.corners[:, [0, 3, 4, 7], :2]
            yaw = sdc_planning_gt[0, t, 2].to(traj.dtype)
            for b in range(batch_size):
                for g in range(num_samples):
                    sdc_box = self.to_corners([
                        traj[b, g, t, 0], traj[b, g, t, 1], self.w, self.h, yaw])
                    for j in range(gt_corners.shape[0]):
                        penalty[b, g] += self.inter_bbox(
                            sdc_box, gt_corners[j].to(traj.device))
        return penalty


@LOSSES.register_module()
class PlannerReward(nn.Module):
    def __init__(
        self,
        planning_steps=6,
        reward_ade_w=1.0,
        reward_fde_w=1.0,
        reward_collision_w=2.5,
        reward_comfort_w=0.1,
        collision_delta=0.5,
    ):
        super().__init__()
        self.planning_steps = planning_steps
        self.reward_ade_w = reward_ade_w
        self.reward_fde_w = reward_fde_w
        self.reward_collision_w = reward_collision_w
        self.reward_comfort_w = reward_comfort_w
        self.collision_helper = CollisionRewardHelper(delta=collision_delta)

    def forward(self, traj_samples, sdc_planning, sdc_planning_mask, future_gt_bbox=None):
        gt = _planning_xy_target(sdc_planning, self.planning_steps)
        mask = compute_timestep_mask(sdc_planning_mask, self.planning_steps)

        ade = masked_ade(traj_samples, gt, mask)
        fde = masked_fde(traj_samples, gt, mask)
        collision = self.collision_helper(
            traj_samples, sdc_planning[0, :, :self.planning_steps, :3], future_gt_bbox)
        comfort = comfort_penalty(traj_samples)

        reward = (
            -self.reward_ade_w * ade
            - self.reward_fde_w * fde
            - self.reward_collision_w * collision
            - self.reward_comfort_w * comfort
        )
        metrics = dict(
            ade=ade.mean(),
            fde=fde.mean(),
            min_ade=ade.min(dim=1).values.mean(),
            min_fde=fde.min(dim=1).values.mean(),
            collision=collision.mean(),
            comfort=comfort.mean(),
            reward_mean=reward.mean(),
            reward_std=reward.std(dim=1).mean(),
        )
        return reward, metrics


def compute_group_advantages(reward):
    """Group-relative normalization over samples dim=1."""
    adv = reward - reward.mean(dim=1, keepdim=True)
    adv = adv / (reward.std(dim=1, keepdim=True) + 1e-8)
    return adv


def gaussian_log_prob(increments, mean, log_std, min_log_std=-5.0, max_log_std=2.0):
    """Diagonal Gaussian log prob summed over T and xy. Returns [B, G]."""
    log_std = log_std.clamp(min=min_log_std, max=max_log_std)
    std = log_std.exp()
    var = std.pow(2)
    while mean.dim() < increments.dim():
        mean = mean.unsqueeze(1)
    log_std = log_std.view(1, 1, *log_std.shape)
    diff = increments - mean
    log_prob = -0.5 * (
        diff.pow(2) / var
        + 2 * log_std
        + LOG_2PI
    )
    return log_prob.sum(dim=(-1, -2))


def gaussian_entropy(log_std, planning_steps=6, min_log_std=-5.0, max_log_std=2.0):
    log_std = log_std.clamp(min=min_log_std, max=max_log_std)
    entropy = 0.5 * (1 + LOG_2PI + 2 * log_std)
    return entropy.sum() / planning_steps


def grpo_surrogate_loss(new_log_prob, old_log_prob, advantages, clip_eps=0.2):
    ratio = torch.exp(new_log_prob - old_log_prob)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    loss = -torch.min(surr1, surr2).mean()
    clipped = (ratio != torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)).float()
    metrics = dict(
        ppo_ratio=ratio.mean(),
        clip_fraction=clipped.mean(),
    )
    return loss, metrics


def reference_kl_loss(ref_log_prob, new_log_prob, kl_coef=0.01):
    kl = (ref_log_prob - new_log_prob).mean()
    return kl_coef * kl, dict(kl=kl)
