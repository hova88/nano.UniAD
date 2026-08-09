#!/usr/bin/env python3
"""Train GRPO phases iteratively until mean-path waypoints fit GT."""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON = os.environ.get('UNIAD_PYTHON', '/root/miniconda3/envs/uniad2.0/bin/python')

FIT_PHASES = [
    {
        'name': 'phase4_fit_gt',
        'config': 'projects/configs/planner_posttrain/phase4_fit_gt.py',
    },
    {
        'name': 'phase5_tight_fit',
        'config': 'projects/configs/planner_posttrain/phase5_tight_fit.py',
    },
    {
        'name': 'phase6_gt_anchor',
        'config': 'projects/configs/planner_posttrain/phase6_gt_anchor.py',
    },
]

DEFAULT_EVAL_INDICES = [8, 24, 48, 96, 160, 240, 32, 64, 128, 192, 280, 300]


def latest_checkpoint(work_dir: str) -> str | None:
    latest = os.path.join(work_dir, 'latest.pth')
    if os.path.isfile(latest):
        return latest
    candidates = sorted(glob.glob(os.path.join(work_dir, 'epoch_*.pth')))
    return candidates[-1] if candidates else None


def run_train(config: str, work_dir: str, gpu: int) -> int:
    os.makedirs(work_dir, exist_ok=True)
    cmd = [
        PYTHON,
        'tools/train.py',
        config,
        '--gpus', '1',
        '--no-validate',
        '--work-dir', work_dir,
    ]
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    env['PYTHONPATH'] = REPO_ROOT
    print('\n=== train ===')
    print(' '.join(cmd))
    return subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode


def run_waypoint_eval(
    checkpoint: str,
    output: str,
    indices: list[int],
    gpu: int,
) -> dict:
    cmd = [
        PYTHON,
        'tools/export_planner_waypoints.py',
        '--grpo-checkpoint', checkpoint,
        '--indices', *[str(i) for i in indices],
        '--output', output,
    ]
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    env['PYTHONPATH'] = REPO_ROOT
    print('\n=== eval waypoints ===')
    print(' '.join(cmd))
    rc = subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode
    if rc != 0 or not os.path.isfile(output):
        return {'status': 'failed', 'returncode': rc}

    with open(output) as handle:
        payload = json.load(handle)
    ades = [s['metrics']['ade_grpo_mean'] for s in payload['samples']]
    fdes = [s['metrics']['fde_grpo_mean'] for s in payload['samples']]
    return {
        'status': 'ok',
        'num_samples': len(ades),
        'mean_ade': sum(ades) / len(ades),
        'max_ade': max(ades),
        'median_ade': sorted(ades)[len(ades) // 2],
        'mean_fde': sum(fdes) / len(fdes),
        'max_fde': max(fdes),
        'per_sample': {
            str(s['sample_index']): s['metrics']['ade_grpo_mean']
            for s in payload['samples']
        },
    }


def meets_target(metrics: dict, mean_ade: float, max_ade: float, mean_fde: float) -> bool:
    if metrics.get('status') != 'ok':
        return False
    return (
        metrics['mean_ade'] <= mean_ade
        and metrics['max_ade'] <= max_ade
        and metrics['mean_fde'] <= mean_fde
    )


def write_manifest(work_root: str, rounds: list) -> str:
    path = os.path.join(work_root, 'fit_campaign.json')
    payload = {
        'schema': 'uniad/planner-grpo-fit-v1',
        'updated_at_utc': datetime.now(timezone.utc).isoformat(),
        'rounds': rounds,
    }
    with open(path, 'w') as handle:
        json.dump(payload, handle, indent=2)
        handle.write('\n')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--work-root',
        default='projects/work_dirs/planner_posttrain/campaign',
    )
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--mean-ade', type=float, default=0.50,
                        help='Stop when mean GRPO-mean ADE <= this (meters)')
    parser.add_argument('--max-ade', type=float, default=1.50,
                        help='Stop when worst-case GRPO-mean ADE <= this (meters)')
    parser.add_argument('--mean-fde', type=float, default=1.00,
                        help='Stop when mean GRPO-mean FDE <= this (meters)')
    parser.add_argument('--eval-indices', type=int, nargs='*',
                        default=DEFAULT_EVAL_INDICES)
    parser.add_argument('--phases', nargs='*', default=None)
    parser.add_argument('--skip-report', action='store_true')
    args = parser.parse_args()

    work_root = args.work_root
    if not os.path.isabs(work_root):
        work_root = os.path.join(REPO_ROOT, work_root)

    phases = FIT_PHASES
    if args.phases:
        names = set(args.phases)
        phases = [p for p in FIT_PHASES if p['name'] in names]

    rounds = []
    best = None

    for phase in phases:
        work_dir = os.path.join(work_root, phase['name'])
        rc = run_train(phase['config'], work_dir, args.gpu)
        ckpt = latest_checkpoint(work_dir)
        eval_path = os.path.join(
            REPO_ROOT, 'docs/planner_grpo_lora',
            f'waypoint_viz_{phase["name"]}.json',
        )
        metrics = {}
        if rc == 0 and ckpt:
            metrics = run_waypoint_eval(
                ckpt, eval_path, args.eval_indices, args.gpu)

        round_info = {
            'phase': phase['name'],
            'train_returncode': rc,
            'checkpoint': ckpt,
            'metrics': metrics,
            'target': {
                'mean_ade': args.mean_ade,
                'max_ade': args.max_ade,
                'mean_fde': args.mean_fde,
            },
        }
        rounds.append(round_info)
        write_manifest(work_root, rounds)

        if metrics.get('status') == 'ok':
            print(
                f"\n{phase['name']}: mean_ade={metrics['mean_ade']:.3f}m "
                f"max_ade={metrics['max_ade']:.3f}m mean_fde={metrics['mean_fde']:.3f}m")
            if best is None or metrics['mean_ade'] < best['metrics']['mean_ade']:
                best = round_info
            if meets_target(metrics, args.mean_ade, args.max_ade, args.mean_fde):
                print('\nTarget reached — stopping.')
                break
        else:
            print(f"\n{phase['name']}: training or eval failed (rc={rc})")

    if best and best.get('checkpoint'):
        best_out = os.path.join(REPO_ROOT, 'docs/planner_grpo_lora/waypoint_viz.json')
        subprocess.run([
            PYTHON, 'tools/export_planner_waypoints.py',
            '--grpo-checkpoint', best['checkpoint'],
            '--indices', *[str(i) for i in args.eval_indices],
            '--output', best_out,
        ], cwd=REPO_ROOT, env={
            **os.environ,
            'CUDA_VISIBLE_DEVICES': str(args.gpu),
            'PYTHONPATH': REPO_ROOT,
        })

    if not args.skip_report:
        subprocess.run([
            PYTHON, 'tools/analyze_planner_grpo_campaign.py',
            '--campaign-root', work_root,
        ], cwd=REPO_ROOT, check=False)
        subprocess.run([
            PYTHON, 'tools/render_planner_grpo_report.py',
            '--campaign-root', work_root,
            '--skip-analyze',
        ], cwd=REPO_ROOT, check=False)

    manifest = write_manifest(work_root, rounds)
    print(f'\nFit campaign log: {manifest}')
    if best:
        m = best['metrics']
        print(f"Best so far: {best['phase']} mean_ade={m.get('mean_ade', '?'):.3f}m")
    return 0


if __name__ == '__main__':
    sys.exit(main())
