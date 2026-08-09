#!/usr/bin/env python3
"""Export GT vs SFT vs GRPO waypoint trajectories for blog visualization."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mmcv import Config
from mmcv.runner import load_checkpoint
from mmcv.parallel import MMDataParallel
from mmdet3d.models import build_model
from mmdet.apis import set_random_seed

from projects.mmdet3d_plugin.losses.grpo_loss import (
    _planning_xy_target,
    compute_timestep_mask,
)
from projects.mmdet3d_plugin.models.utils.lora import set_planning_head_lora_enabled


def import_plugin(cfg):
    if cfg.get('plugin'):
        import importlib
        plugin_dir = cfg.get('plugin_dir', 'projects/mmdet3d_plugin/')
        parts = plugin_dir.rstrip('/').split('/')
        module_path = parts[0]
        for part in parts[1:]:
            module_path += '.' + part
        importlib.import_module(module_path)


def _dc_tensor(batch, key):
    val = batch[key].data[0]
    if isinstance(val, list):
        val = val[0]
    return val


def extract_gt(batch, planning_steps=6):
    sdc_planning = _dc_tensor(batch, 'sdc_planning')
    sdc_mask = _dc_tensor(batch, 'sdc_planning_mask')
    if sdc_planning.dim() == 2:
        sdc_planning = sdc_planning.unsqueeze(0).unsqueeze(0)
    elif sdc_planning.dim() == 3:
        sdc_planning = sdc_planning.unsqueeze(0)
    if sdc_mask.dim() == 2:
        sdc_mask = sdc_mask.unsqueeze(0).unsqueeze(0)
    elif sdc_mask.dim() == 3:
        sdc_mask = sdc_mask.unsqueeze(0)
    gt = _planning_xy_target(sdc_planning, planning_steps)
    gt_xy = gt[0].cpu().numpy()
    mask = compute_timestep_mask(sdc_mask, planning_steps)[0].cpu().numpy()
    return gt_xy, mask


def traj_to_xy(traj):
    arr = traj.detach().cpu().numpy() if torch.is_tensor(traj) else np.asarray(traj)
    if arr.ndim == 4:
        arr = arr[0, 0]
    elif arr.ndim == 3:
        arr = arr[0]
    return arr[:6, :2]


class GrpoPlanningCapture:
    """Capture forward_train context, mean trajectory, and enable sample export."""

    def __init__(self):
        self.ctx = {}
        self.traj = None

    def install(self, model_dp):
        head = model_dp.module.planning_head
        self._orig = head.forward_train

        def wrapped(bev_embed, outs_motion=None, *args, **kwargs):
            outs_motion = outs_motion or {}
            self.ctx = {
                'bev_embed': bev_embed,
                'bev_pos': outs_motion['bev_pos'],
                'sdc_traj_query': outs_motion['sdc_traj_query'],
                'sdc_track_query': outs_motion['sdc_track_query'],
                'command': kwargs.get('command', args[2] if len(args) > 2 else None),
            }
            result = self._orig(bev_embed, outs_motion, *args, **kwargs)
            self.traj = result['outs_motion']['sdc_traj']
            return result

        head.forward_train = wrapped

    def remove(self, model_dp):
        model_dp.module.planning_head.forward_train = self._orig


class TrajectoryCapture:
    def __init__(self):
        self.traj = None

    def install(self, model_dp):
        head = model_dp.module.planning_head
        self._orig = head.forward_train

        def wrapped(*args, **kwargs):
            result = self._orig(*args, **kwargs)
            self.traj = result['outs_motion']['sdc_traj']
            return result

        head.forward_train = wrapped

    def remove(self, model_dp):
        model_dp.module.planning_head.forward_train = self._orig


@torch.no_grad()
def run_mean_waypoints(model_dp, batch, traj_capture):
    traj_capture.traj = None
    model_dp.train_step(batch, optimizer=None)
    if traj_capture.traj is None:
        raise RuntimeError('planning head forward_train did not run')
    return traj_to_xy(traj_capture.traj)


@torch.no_grad()
def run_grpo_samples(model_dp, batch, grpo_capture, num_samples=8):
    grpo_capture.ctx = {}
    grpo_capture.traj = None
    model_dp.train_step(batch, optimizer=None)
    ctx = grpo_capture.ctx
    if not ctx:
        raise RuntimeError('planning head context not captured')
    head = model_dp.module.planning_head
    plan_query = head._encode_plan_query(
        ctx['bev_embed'], ctx['bev_pos'],
        ctx['sdc_traj_query'], ctx['sdc_track_query'], ctx['command'])
    was_training = head.training
    head.train()
    increments, _, _ = head._sample_increments(
        head._predict_mean_increments(plan_query), num_samples)
    samples = head._increments_to_positions(increments)[0].cpu().numpy()
    head.train(was_training)
    return samples.tolist()


def build_model_dp(cfg, checkpoint, device, lora_enabled=True):
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, checkpoint, map_location='cpu')
    if hasattr(model, 'planning_head'):
        set_planning_head_lora_enabled(model.planning_head, lora_enabled)
    model = model.to(device).eval()
    if device.type == 'cuda':
        return MMDataParallel(model, device_ids=[0])
    return model


class IndexSelectDataset:
    """Wrap a dataset to iterate a fixed list of underlying indices."""

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.dataset[self.indices[i]]


def svg_waypoint_plot(gt, sft, grpo_mean, grpo_samples, mask, title, size=360, pad=40):
    """BEV SVG: x forward, y lateral (ego frame)."""
    pts = [gt, sft, grpo_mean]
    for s in grpo_samples:
        pts.append(s)
    all_xy = np.concatenate([np.asarray(p) for p in pts if len(p)], axis=0)
    xmin, ymin = all_xy.min(0) - 2
    xmax, ymax = all_xy.max(0) + 2
    if xmax - xmin < 1:
        xmax = xmin + 10
    if ymax - ymin < 1:
        ymax = ymin + 10

    def tx(x):
        return pad + (x - xmin) / (xmax - xmin) * (size - 2 * pad)

    def ty(y):
        return size - pad - (y - ymin) / (ymax - ymin) * (size - 2 * pad)

    def poly(points, color, width=2, dash=None):
        if len(points) == 0:
            return ''
        ds = f' stroke-dasharray="{dash}"' if dash else ''
        coords = ' '.join(f'{tx(p[0]):.1f},{ty(p[1]):.1f}' for p in points)
        return f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{ds} points="{coords}"/>'

    sample_lines = ''
    for i, s in enumerate(grpo_samples):
        alpha = 0.35 + 0.4 * (i / max(len(grpo_samples) - 1, 1))
        sample_lines += poly(s, f'rgba(147,51,234,{alpha:.2f})', width=1.5, dash='4,3')

    return f'''<svg viewBox="0 0 {size} {size}" xmlns="http://www.w3.org/2000/svg" class="wp-svg">
      <rect width="{size}" height="{size}" fill="#fafaf9"/>
      <text x="{pad}" y="18" font-size="11" fill="#444">{title}</text>
      <circle cx="{tx(0)}" cy="{ty(0)}" r="5" fill="#1c1917"/>
      <text x="{tx(0)+8}" y="{ty(0)+4}" font-size="9" fill="#666">ego</text>
      {poly(gt, '#059669', width=3)}
      {poly(sft, '#78716c', width=2.5, dash='6,4')}
      {poly(grpo_mean, '#2563eb', width=3)}
      {sample_lines}
      <g font-size="9" fill="#57534e">
        <rect x="{size-120}" y="{size-58}" width="10" height="3" fill="#059669"/><text x="{size-105}" y="{size-52}">GT</text>
        <rect x="{size-120}" y="{size-44}" width="10" height="3" fill="#78716c"/><text x="{size-105}" y="{size-38}">SFT</text>
        <rect x="{size-120}" y="{size-30}" width="10" height="3" fill="#2563eb"/><text x="{size-105}" y="{size-24}">GRPO mean</text>
        <rect x="{size-120}" y="{size-16}" width="10" height="3" fill="#9333ea"/><text x="{size-105}" y="{size-10}">GRPO samples</text>
      </g>
    </svg>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='projects/configs/planner_posttrain/phase3_sota.py')
    parser.add_argument('--sft-checkpoint', default='ckpts/uniad_base_e2e.pth')
    parser.add_argument(
        '--grpo-checkpoint',
        default='projects/work_dirs/planner_posttrain/campaign/phase3_sota/epoch_3.pth',
    )
    parser.add_argument('--indices', type=int, nargs='+', default=[8, 24, 48, 96, 160, 240])
    parser.add_argument('--num-samples', type=int, default=8)
    parser.add_argument('--output', default='docs/planner_grpo_lora/waypoint_viz.json')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    cfg = Config.fromfile(os.path.join(REPO_ROOT, args.config))
    import_plugin(cfg)
    cfg.data.export = cfg.data.train.copy()
    cfg.data.export.test_mode = False
    for k in ('samples_per_gpu', 'workers_per_gpu', 'smoke_index', 'max_train_samples'):
        cfg.data.export.pop(k, None)

    set_random_seed(args.seed, deterministic=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    from projects.mmdet3d_plugin.datasets import custom_build_dataset
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader

    dataset = custom_build_dataset(cfg.data.export, dict(test_mode=False))
    subset = IndexSelectDataset(dataset, args.indices)
    loader = build_dataloader(
        subset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        num_gpus=1,
        dist=False,
        shuffle=False,
        shuffler_sampler=cfg.data.get('shuffler_sampler'),
        nonshuffler_sampler=cfg.data.get('nonshuffler_sampler'),
    )

    sft_ckpt = os.path.join(REPO_ROOT, args.sft_checkpoint)
    grpo_ckpt = os.path.join(REPO_ROOT, args.grpo_checkpoint)
    model_sft = build_model_dp(cfg, sft_ckpt, device, lora_enabled=False)
    model_grpo = build_model_dp(cfg, grpo_ckpt, device, lora_enabled=True)
    ctx_capture = GrpoPlanningCapture()
    sft_traj = TrajectoryCapture()
    ctx_capture.install(model_grpo)
    sft_traj.install(model_sft)

    records = []
    try:
        for batch_idx, batch in enumerate(loader):
            idx = args.indices[batch_idx]
            gt, mask = extract_gt(batch)
            sft = run_mean_waypoints(model_sft, batch, sft_traj)
            grpo_mean = run_mean_waypoints(model_grpo, batch, ctx_capture)
            grpo_samples = run_grpo_samples(
                model_grpo, batch, ctx_capture, args.num_samples)

            ade_sft = float(np.linalg.norm(sft - gt, axis=-1).mean())
            ade_grpo = float(np.linalg.norm(grpo_mean - gt, axis=-1).mean())
            fde_sft = float(np.linalg.norm(sft[-1] - gt[-1]))
            fde_grpo = float(np.linalg.norm(grpo_mean[-1] - gt[-1]))
            sample_ades = [
                float(np.linalg.norm(np.asarray(s) - gt, axis=-1).mean())
                for s in grpo_samples
            ]

            title = f'sample idx={idx}'
            svg = svg_waypoint_plot(gt, sft, grpo_mean, grpo_samples, mask, title)
            records.append({
                'sample_index': idx,
                'gt_waypoints': gt.tolist(),
                'valid_mask': mask.tolist(),
                'sft_waypoints': sft.tolist(),
                'grpo_mean_waypoints': grpo_mean.tolist(),
                'grpo_sample_waypoints': grpo_samples,
                'metrics': {
                    'ade_sft': ade_sft,
                    'ade_grpo_mean': ade_grpo,
                    'fde_sft': fde_sft,
                    'fde_grpo_mean': fde_grpo,
                    'min_sample_ade': min(sample_ades),
                    'mean_sample_ade': float(np.mean(sample_ades)),
                },
                'svg': svg,
            })
            print(
                f'idx={idx} ADE sft={ade_sft:.3f} grpo={ade_grpo:.3f} '
                f'min_sample={min(sample_ades):.3f}')
    finally:
        ctx_capture.remove(model_grpo)
        sft_traj.remove(model_sft)

    out_path = args.output
    if not os.path.isabs(out_path):
        out_path = os.path.join(REPO_ROOT, out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        'schema': 'uniad/planner-waypoint-viz-v2',
        'generated_at_utc': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        'provenance': {
            'config': args.config,
            'sft_checkpoint': args.sft_checkpoint,
            'grpo_checkpoint': args.grpo_checkpoint,
            'seed': args.seed,
            'rollouts_per_sample': args.num_samples,
            'sample_indices': args.indices,
        },
        'num_planning_steps': 6,
        'coordinate_frame': 'ego lidar (x forward, y left)',
        'samples': records,
    }
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)
        f.write('\n')
    print(f'Wrote {out_path} ({len(records)} scenes)')


if __name__ == '__main__':
    main()
