#!/usr/bin/env python3
"""Run the planner GRPO + LoRA experiment campaign and render the HTML report."""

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

PHASES = [
    {
        'name': 'phase0_smoke',
        'config': 'projects/configs/planner_posttrain/phase0_smoke.py',
        'resume_from_prev': False,
    },
    {
        'name': 'phase1_warmup',
        'config': 'projects/configs/planner_posttrain/phase1_warmup.py',
        'resume_from_prev': False,
    },
    {
        'name': 'phase2_grpo',
        'config': 'projects/configs/planner_posttrain/phase2_grpo.py',
        'resume_from_prev': True,
    },
    {
        'name': 'phase3_sota',
        'config': 'projects/configs/planner_posttrain/phase3_sota.py',
        'resume_from_prev': True,
    },
]


def latest_checkpoint(work_dir: str) -> str | None:
    pattern = os.path.join(work_dir, 'epoch_*.pth')
    candidates = sorted(glob.glob(pattern))
    return candidates[-1] if candidates else None


def summarize_jsonl(jsonl_path: str) -> dict:
    if not os.path.exists(jsonl_path):
        return {}
    rows = []
    with open(jsonl_path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return {}
    return {
        'iters': len(rows),
        'final_loss': rows[-1].get('loss'),
        'final_min_ade': rows[-1].get('min_ade'),
        'final_min_fde': rows[-1].get('min_fde'),
        'best_min_ade': min(r.get('min_ade', float('inf')) for r in rows),
        'best_min_fde': min(r.get('min_fde', float('inf')) for r in rows),
        'mean_reward': sum(r.get('reward_mean', 0.0) for r in rows) / len(rows),
    }


def run_phase(phase: dict, work_root: str, gpu: int, dry_run: bool) -> dict:
    work_dir = os.path.join(work_root, phase['name'])
    os.makedirs(work_dir, exist_ok=True)
    cmd = [
        PYTHON,
        'tools/train.py',
        phase['config'],
        '--gpus', '1',
        '--no-validate',
        '--work-dir', work_dir,
    ]
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    env['PYTHONPATH'] = REPO_ROOT

    if phase['resume_from_prev']:
        prev_idx = PHASES.index(phase) - 1
        if prev_idx >= 0:
            prev_ckpt = latest_checkpoint(os.path.join(work_root, PHASES[prev_idx]['name']))
            if prev_ckpt:
                cmd.extend(['--cfg-options', f'load_from={prev_ckpt}'])

    print(f"\n=== Running {phase['name']} ===")
    print(' '.join(cmd))
    if dry_run:
        return {'phase': phase['name'], 'status': 'dry_run', 'work_dir': work_dir}

    result = subprocess.run(cmd, cwd=REPO_ROOT, env=env)
    summary = summarize_jsonl(os.path.join(work_dir, 'experiment_log.jsonl'))
    return {
        'phase': phase['name'],
        'status': 'ok' if result.returncode == 0 else 'failed',
        'returncode': result.returncode,
        'work_dir': work_dir,
        'summary': summary,
    }


def write_campaign_manifest(work_root: str, results: list) -> str:
    manifest = {
        'schema': 'uniad/planner-grpo-campaign-v1',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'work_root': work_root,
        'phases': results,
    }
    path = os.path.join(work_root, 'campaign_manifest.json')
    with open(path, 'w') as handle:
        json.dump(manifest, handle, indent=2)
        handle.write('\n')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--work-root',
        default='projects/work_dirs/planner_posttrain/campaign',
        help='Root directory for all phase work dirs',
    )
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--phases', nargs='*', default=None, help='Subset of phase names')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--skip-report', action='store_true')
    args = parser.parse_args()

    selected = PHASES
    if args.phases:
        names = set(args.phases)
        selected = [p for p in PHASES if p['name'] in names]

    results = []
    for phase in selected:
        results.append(run_phase(phase, args.work_root, args.gpu, args.dry_run))

    manifest_path = write_campaign_manifest(args.work_root, results)
    print(f'\nCampaign manifest: {manifest_path}')

    if not args.skip_report and not args.dry_run:
        report_cmd = [
            PYTHON,
            'tools/render_planner_grpo_report.py',
            '--campaign-root', args.work_root,
            '--output', 'docs/planner_grpo_lora/index.html',
        ]
        subprocess.run(report_cmd, cwd=REPO_ROOT, check=False)

    failed = [r for r in results if r.get('status') == 'failed']
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
