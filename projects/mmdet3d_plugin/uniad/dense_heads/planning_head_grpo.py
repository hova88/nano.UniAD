#---------------------------------------------------------------------------------#
# UniAD: Planning-oriented Autonomous Driving (https://arxiv.org/abs/2212.10156)  #
# Source code: https://github.com/OpenDriveLab/UniAD                              #
# Copyright (c) OpenDriveLab. All rights reserved.                                #
#---------------------------------------------------------------------------------#

import torch
import torch.nn as nn
from einops import rearrange
from mmdet.models.builder import HEADS, build_loss

from projects.mmdet3d_plugin.losses.grpo_loss import (
    PlannerReward,
    compute_group_advantages,
    gaussian_entropy,
    gaussian_log_prob,
    grpo_surrogate_loss,
    reference_kl_loss,
)
from projects.mmdet3d_plugin.models.utils.lora import (
    apply_lora_to_planning_head,
    iter_planning_head_lora_parameters,
    set_planning_head_lora_enabled,
)
from .planning_head import PlanningHeadSingleMode


@HEADS.register_module()
class PlanningHeadGRPO(PlanningHeadSingleMode):
    """Planning head with Gaussian policy GRPO and LoRA adapters."""

    def __init__(
        self,
        bev_h=200,
        bev_w=200,
        embed_dims=256,
        planning_steps=6,
        loss_planning=None,
        loss_collision=None,
        planning_eval=False,
        use_col_optim=False,
        col_optim_args=dict(
            occ_filter_range=5.0,
            sigma=1.0,
            alpha_collision=5.0,
        ),
        with_adapter=False,
        grpo=None,
    ):
        if loss_collision is None:
            loss_collision = []
        if grpo is None:
            grpo = {}

        super().__init__(
            bev_h=bev_h,
            bev_w=bev_w,
            embed_dims=embed_dims,
            planning_steps=planning_steps,
            loss_planning=loss_planning,
            loss_collision=loss_collision,
            planning_eval=planning_eval,
            use_col_optim=use_col_optim,
            col_optim_args=col_optim_args,
            with_adapter=with_adapter,
        )

        self.grpo_cfg = dict(
            num_samples=4,
            clip_eps=0.2,
            kl_coef=0.01,
            aux_loss_weight=1.0,
            lora_rank=8,
            lora_alpha=16.0,
            lora_dropout=0.0,
            reward_ade_w=1.0,
            reward_fde_w=1.0,
            reward_collision_w=2.5,
            reward_comfort_w=0.1,
            min_log_std=-5.0,
            max_log_std=2.0,
        )
        self.grpo_cfg.update(grpo)

        apply_lora_to_planning_head(
            self,
            rank=self.grpo_cfg['lora_rank'],
            alpha=self.grpo_cfg['lora_alpha'],
            dropout=self.grpo_cfg['lora_dropout'],
        )
        self.log_std = nn.Parameter(torch.zeros(planning_steps, 2))
        self.planner_reward = PlannerReward(
            planning_steps=planning_steps,
            reward_ade_w=self.grpo_cfg['reward_ade_w'],
            reward_fde_w=self.grpo_cfg['reward_fde_w'],
            reward_collision_w=self.grpo_cfg['reward_collision_w'],
            reward_comfort_w=self.grpo_cfg['reward_comfort_w'],
        )

    def _set_lora_enabled(self, enabled):
        set_planning_head_lora_enabled(self, enabled)

    def _encode_plan_query(
        self,
        bev_embed,
        bev_pos,
        sdc_traj_query,
        sdc_track_query,
        command,
    ):
        sdc_track_query = sdc_track_query.detach()
        sdc_traj_query = sdc_traj_query[-1]
        num_modes = sdc_traj_query.shape[1]
        sdc_track_query = sdc_track_query[:, None].expand(-1, num_modes, -1)

        if torch.is_tensor(command):
            command = command.long()
            if command.dim() == 0:
                command = command.view(1)
        else:
            command = torch.tensor([command], device=bev_embed.device, dtype=torch.long)

        navi_embed = self.navi_embed.weight[command]
        navi_embed = navi_embed[:, None].expand(-1, num_modes, -1)
        plan_query = torch.cat([sdc_traj_query, sdc_track_query, navi_embed], dim=-1)
        plan_query = self.mlp_fuser(plan_query).max(1, keepdim=True)[0]
        plan_query = rearrange(plan_query, 'b p c -> p b c')

        bev_pos = rearrange(bev_pos, 'b c h w -> (h w) b c')
        bev_feat = bev_embed + bev_pos

        if self.with_adapter:
            bev_feat = rearrange(
                bev_feat, '(h w) b c -> b c h w', h=self.bev_h, w=self.bev_w)
            bev_feat = bev_feat + self.bev_adapter(bev_feat)
            bev_feat = rearrange(bev_feat, 'b c h w -> (h w) b c')

        pos_embed = self.pos_embed.weight
        plan_query = plan_query + pos_embed[None]
        plan_query = self.attn_module(plan_query, bev_feat)
        return plan_query

    def _predict_mean_increments(self, plan_query):
        mean = self.reg_branch(plan_query).view(-1, self.planning_steps, 2)
        return mean

    @staticmethod
    def _increments_to_positions(increments):
        return torch.cumsum(increments, dim=-2)

    def _sample_increments(self, mean, num_samples):
        batch_size = mean.shape[0]
        log_std = self.log_std.clamp(
            min=self.grpo_cfg['min_log_std'],
            max=self.grpo_cfg['max_log_std'],
        )
        std = log_std.exp()
        noise = torch.randn(
            batch_size,
            num_samples,
            self.planning_steps,
            2,
            device=mean.device,
            dtype=mean.dtype,
        )
        mean_expanded = mean.unsqueeze(1)
        std_expanded = std.view(1, 1, self.planning_steps, 2)
        increments = mean_expanded + std_expanded * noise
        return increments, mean_expanded, log_std

    def _policy_log_prob(self, increments, mean, log_std):
        return gaussian_log_prob(
            increments,
            mean,
            log_std,
            min_log_std=self.grpo_cfg['min_log_std'],
            max_log_std=self.grpo_cfg['max_log_std'],
        )

    def forward(
        self,
        bev_embed,
        occ_mask,
        bev_pos,
        sdc_traj_query,
        sdc_track_query,
        command,
    ):
        plan_query = self._encode_plan_query(
            bev_embed, bev_pos, sdc_traj_query, sdc_track_query, command)
        mean_increments = self._predict_mean_increments(plan_query)
        sdc_traj_all = self._increments_to_positions(mean_increments)
        sdc_traj_all = sdc_traj_all.unsqueeze(0)

        if self.use_col_optim and not self.training:
            assert occ_mask is not None
            sdc_traj_all = self.collision_optimization(sdc_traj_all, occ_mask)

        return dict(
            sdc_traj=sdc_traj_all,
            sdc_traj_all=sdc_traj_all,
        )

    def forward_train(
        self,
        bev_embed,
        outs_motion={},
        sdc_planning=None,
        sdc_planning_mask=None,
        command=None,
        gt_future_boxes=None,
    ):
        sdc_traj_query = outs_motion['sdc_traj_query']
        sdc_track_query = outs_motion['sdc_track_query']
        bev_pos = outs_motion['bev_pos']

        plan_query = self._encode_plan_query(
            bev_embed, bev_pos, sdc_traj_query, sdc_track_query, command)
        mean_increments = self._predict_mean_increments(plan_query)
        num_samples = self.grpo_cfg['num_samples']

        increments, mean_expanded, log_std = self._sample_increments(
            mean_increments, num_samples)
        traj_samples = self._increments_to_positions(increments)

        old_log_prob = self._policy_log_prob(
            increments, mean_expanded, log_std).detach()
        new_log_prob = self._policy_log_prob(
            increments, mean_expanded, log_std)

        self._set_lora_enabled(False)
        with torch.no_grad():
            ref_mean = self._predict_mean_increments(plan_query)
            ref_mean_expanded = ref_mean.unsqueeze(1)
            ref_log_prob = self._policy_log_prob(
                increments, ref_mean_expanded, log_std)
        self._set_lora_enabled(True)

        reward, reward_metrics = self.planner_reward(
            traj_samples, sdc_planning, sdc_planning_mask, gt_future_boxes)
        advantages = compute_group_advantages(reward)

        loss_grpo, grpo_metrics = grpo_surrogate_loss(
            new_log_prob, old_log_prob, advantages, self.grpo_cfg['clip_eps'])
        loss_kl, kl_metrics = reference_kl_loss(
            ref_log_prob, new_log_prob, self.grpo_cfg['kl_coef'])

        mean_traj = self._increments_to_positions(mean_increments).unsqueeze(0)
        loss_aux = self.loss_planning(
            mean_traj,
            sdc_planning[0, :, :self.planning_steps, :2],
            torch.any(sdc_planning_mask[0, :, :self.planning_steps], dim=-1),
        )

        entropy = gaussian_entropy(
            log_std,
            planning_steps=self.planning_steps,
            min_log_std=self.grpo_cfg['min_log_std'],
            max_log_std=self.grpo_cfg['max_log_std'],
        )

        losses = dict(
            loss_grpo=loss_grpo,
            loss_kl=loss_kl,
            loss_ade=loss_aux * self.grpo_cfg['aux_loss_weight'],
            reward_mean=reward_metrics['reward_mean'],
            reward_std=reward_metrics['reward_std'],
            ade=reward_metrics['ade'],
            fde=reward_metrics['fde'],
            min_ade=reward_metrics['min_ade'],
            min_fde=reward_metrics['min_fde'],
            collision=reward_metrics['collision'],
            comfort=reward_metrics['comfort'],
            entropy=entropy,
            ppo_ratio=grpo_metrics['ppo_ratio'],
            clip_fraction=grpo_metrics['clip_fraction'],
            kl=kl_metrics['kl'],
        )

        outs_planning = dict(
            sdc_traj=mean_traj,
            sdc_traj_all=mean_traj,
            traj_samples=traj_samples,
            log_prob=new_log_prob,
        )
        return dict(losses=losses, outs_motion=outs_planning)

    def freeze_for_posttrain(self):
        for param in self.parameters():
            param.requires_grad = False
        for lora_param in iter_planning_head_lora_parameters(self):
            lora_param.requires_grad = True
        self.log_std.requires_grad = True
        if self.with_adapter:
            self.bev_adapter.requires_grad_(False)
            self.bev_adapter.eval()
