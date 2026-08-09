#!/usr/bin/env python3
"""Analyze planner GRPO campaign logs into structured report data."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from datetime import datetime, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PHASE_ORDER = [
    'phase0_smoke', 'phase1_warmup', 'phase2_grpo', 'phase3_sota',
    'phase4_fit_gt', 'phase5_tight_fit', 'phase6_gt_anchor',
]

PHASE_META = {
    'phase0_smoke': {
        'title': 'Phase 0 — Smoke',
        'samples': 1,
        'epochs': 1,
        'intent': 'Verify frozen backbone, LoRA-only grads, and GRPO pipeline.',
    },
    'phase1_warmup': {
        'title': 'Phase 1 — Warmup',
        'samples': 50,
        'epochs': 2,
        'intent': 'High aux ADE, low KL; stabilize LoRA on 50 mini frames.',
    },
    'phase2_grpo': {
        'title': 'Phase 2 — GRPO',
        'samples': 100,
        'epochs': 3,
        'intent': 'Balanced reward weights, rank-16 LoRA, G=6 samples.',
    },
    'phase3_sota': {
        'title': 'Phase 3 — Full-mini GRPO',
        'samples': 323,
        'epochs': 3,
        'intent': 'Full nuScenes mini, G=8, resume from phase2 checkpoint.',
    },
    'phase4_fit_gt': {
        'title': 'Phase 4 — GT fit',
        'samples': 323,
        'epochs': 5,
        'intent': 'Strong aux ADE, tighter policy; resume phase3.',
    },
    'phase5_tight_fit': {
        'title': 'Phase 5 — Tight fit',
        'samples': 323,
        'epochs': 5,
        'intent': 'Higher aux, lower KL; resume phase4.',
    },
    'phase6_gt_anchor': {
        'title': 'Phase 6 — GT anchor',
        'samples': 323,
        'epochs': 8,
        'intent': 'Near-imitation aux=8, minimal exploration; resume phase4 best.',
    },
}

EVOLUTION_STEPS = [
    {
        'version': 'v0',
        'title': 'Initial GRPO + LoRA stack',
        'changes': [
            'PlanningHeadGRPO with Gaussian policy on 6×2 increments',
            'LoRA on mlp_fuser, decoder FFN/out_proj, reg_branch',
            'Group-relative reward: ADE, FDE, collision, comfort',
            'Reference policy = SFT planner with LoRA disabled',
        ],
        'issue': 'LoRA-B initialized to zero → policy ≡ reference at step 0; loss_grpo = loss_kl = 0.',
    },
    {
        'version': 'v1',
        'title': 'LoRA-B small random init',
        'changes': ['lora_B ~ N(0, 1e-3) instead of zeros'],
        'issue': None,
        'observed': 'KL becomes non-zero immediately (≈3e-5 on smoke). A later campaign audit found '
                    'that the single-pass PPO ratio still remained exactly 1.0.',
    },
    {
        'version': 'v2',
        'title': 'Per-iteration JSONL logging',
        'changes': ['PlannerGRPOExperimentHook → experiment_log.jsonl'],
        'issue': None,
    },
    {
        'version': 'v3',
        'title': 'Phased curriculum',
        'changes': [
            'phase1: aux_loss_weight=2, kl_coef=0.001, 50 samples',
            'phase2: rank=16, G=6, balanced rewards, 100 samples',
            'phase3: full mini 323×3, G=8, resume checkpoint chain',
        ],
        'issue': None,
    },
    {
        'version': 'v4',
        'title': 'Campaign observations (nuScenes mini)',
        'changes': [],
        'issue': 'Raw KL can go strongly negative when LoRA policy assigns higher density than reference on sampled actions.',
        'observed': 'Tune kl_coef / add KL clamp before trainval; open-loop minADE=0 on easy frames is not a deployment guarantee.',
    },
    {
        'version': 'v5',
        'title': 'GT-fit iterations (phase4–phase6)',
        'changes': [
            'phase4: aux_loss_weight=2.5, max_log_std=-1.0, 5 epochs on full mini',
            'phase5: aux=4.0, tighter KL — did not beat phase4 on mean-path ADE',
            'phase6: aux=8.0 near-imitation, 8-epoch target schedule',
            'tools/run_grpo_until_fit.py: stop when mean-path ADE ≤ target on 12 eval frames',
        ],
        'issue': 'Hard scenes (sample idx 240, 280) dominate mean-path ADE despite good median (~1 m).',
        'observed': 'Sample-best minADE in logs ≈ 0, but deterministic mean μ still diverges on ~2/12 eval frames.',
    },
]


def load_jsonl(path):
    if not os.path.isfile(path):
        return []
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path):
    if not os.path.isfile(path):
        return {}
    with open(path) as handle:
        return json.load(handle)


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def window_mean(rows, key, frac=0.1):
    if not rows:
        return None
    n = max(1, int(len(rows) * frac))
    vals = [r[key] for r in rows[-n:] if key in r and r[key] is not None]
    return statistics.mean(vals) if vals else None


def summarize_phase(name, rows, manifest):
    meta = PHASE_META.get(name, {'title': name, 'samples': '?', 'epochs': '?', 'intent': ''})
    grpo_cfg = manifest.get('grpo_cfg', {})

    def col(key):
        return [r[key] for r in rows if key in r and r[key] is not None]

    min_ade = col('min_ade')
    min_fde = col('min_fde')
    kl = col('kl')
    reward = col('reward_mean')

    first = rows[0] if rows else {}
    last = rows[-1] if rows else {}

    epoch_stats = []
    if rows:
        by_epoch = {}
        for r in rows:
            e = r.get('epoch', 0)
            by_epoch.setdefault(e, []).append(r)
        for e in sorted(by_epoch):
            er = by_epoch[e]
            epoch_stats.append({
                'epoch': e,
                'iters': len(er),
                'mean_min_ade': statistics.mean([x['min_ade'] for x in er if 'min_ade' in x]),
                'mean_min_fde': statistics.mean([x['min_fde'] for x in er if 'min_fde' in x]),
                'mean_loss': statistics.mean([x['loss'] for x in er if 'loss' in x]),
                'mean_reward': statistics.mean([x['reward_mean'] for x in er if 'reward_mean' in x]),
            })

    expected_iters = None
    if isinstance(meta.get('samples'), int) and isinstance(meta.get('epochs'), int):
        expected_iters = meta['samples'] * meta['epochs']
    completed = bool(rows) and (
        expected_iters is None or len(rows) >= expected_iters)

    return {
        'name': name,
        'meta': meta,
        'grpo_cfg': grpo_cfg,
        'iters': len(rows),
        'expected_iters': expected_iters,
        'status': 'complete' if completed else ('incomplete' if rows else 'missing'),
        'wall_time_sec': manifest.get('wall_time_sec'),
        'first_iter': {
            'min_ade': first.get('min_ade'),
            'min_fde': first.get('min_fde'),
            'loss': first.get('loss'),
            'reward_mean': first.get('reward_mean'),
        },
        'last_iter': {
            'min_ade': last.get('min_ade'),
            'min_fde': last.get('min_fde'),
            'loss': last.get('loss'),
            'reward_mean': last.get('reward_mean'),
        },
        'best_min_ade': min(min_ade) if min_ade else None,
        'best_min_fde': min(min_fde) if min_fde else None,
        'final_min_ade': last.get('min_ade'),
        'final_min_fde': last.get('min_fde'),
        'p50_min_ade': statistics.median(min_ade) if min_ade else None,
        'p10_min_fde': pct(min_fde, 10) if min_fde else None,
        'last10_mean_min_ade': window_mean(rows, 'min_ade', 0.1),
        'last10_mean_min_fde': window_mean(rows, 'min_fde', 0.1),
        'mean_reward': statistics.mean(reward) if reward else None,
        'kl_mean': statistics.mean(kl) if kl else None,
        'kl_min': min(kl) if kl else None,
        'kl_max': max(kl) if kl else None,
        'kl_negative_frac': sum(1 for x in kl if x < 0) / len(kl) if kl else 0,
        'epoch_stats': epoch_stats,
        'series': {
            'global_iter': [r.get('global_iter', i) for i, r in enumerate(rows)],
            'loss': col('loss'),
            'loss_grpo': col('loss_grpo'),
            'loss_kl': col('loss_kl'),
            'loss_ade': col('loss_ade'),
            'min_ade': min_ade,
            'min_fde': min_fde,
            'reward_mean': reward,
            'entropy': col('entropy'),
            'kl': kl,
            'lora_grad_norm': col('lora_grad_norm'),
            'log_std_mean': col('log_std_mean'),
            'ppo_ratio': col('ppo_ratio'),
            'clip_fraction': col('clip_fraction'),
        },
    }


def build_policy_audit(phases_summary):
    ratios = []
    clipped = []
    surrogate = []
    for phase in phases_summary:
        series = phase.get('series', {})
        ratios.extend(series.get('ppo_ratio', []))
        clipped.extend(series.get('clip_fraction', []))
        surrogate.extend(series.get('loss_grpo', []))
    return {
        'num_logged_steps': len(ratios),
        'ppo_ratio_min': min(ratios) if ratios else None,
        'ppo_ratio_max': max(ratios) if ratios else None,
        'clip_fraction_max': max(clipped) if clipped else None,
        'max_abs_loss_grpo': max((abs(x) for x in surrogate), default=None),
        'interpretation': 'single-pass behavior-policy approximation',
    }


def build_global_series(phases):
    """Concatenate phases with cumulative iter offset for global view."""
    global_rows = []
    offset = 0
    boundaries = []
    for name in PHASE_ORDER:
        phase = next((p for p in phases if p['name'] == name), None)
        if not phase or not phase['rows']:
            continue
        boundaries.append({'phase': name, 'start': offset, 'end': offset + len(phase['rows']) - 1})
        for r in phase['rows']:
            global_rows.append({
                'phase': name,
                'global_step': offset + r.get('global_iter', 0),
                'min_ade': r.get('min_ade'),
                'min_fde': r.get('min_fde'),
                'loss': r.get('loss'),
                'reward_mean': r.get('reward_mean'),
            })
        offset += len(phase['rows'])
    return global_rows, boundaries


def build_conclusions(phases_summary, fit_campaign=None):
    p0 = next((p for p in phases_summary if p['name'] == 'phase0_smoke'), None)
    p3 = next((p for p in phases_summary if p['name'] == 'phase3_sota'), None)
    p4 = next((p for p in phases_summary if p['name'] == 'phase4_fit_gt'), None)
    baseline_ade = p0['best_min_ade'] if p0 else None
    baseline_fde = p0['best_min_fde'] if p0 else None
    best_fde = p3['best_min_fde'] if p3 else None
    best_ade = p3['best_min_ade'] if p3 else None

    best_checkpoint = 'projects/work_dirs/planner_posttrain/campaign/phase3_sota/epoch_3.pth'
    mean_path_ade = None
    mean_path_median_ade = None
    mean_path_max_ade = None
    mean_path_fde = None
    best_fit_phase = None

    if fit_campaign and fit_campaign.get('rounds'):
        rounds = [r for r in fit_campaign['rounds'] if r.get('metrics', {}).get('status') == 'ok']
        if rounds:
            best_round = min(rounds, key=lambda r: r['metrics']['mean_ade'])
            best_fit_phase = best_round['phase']
            m = best_round['metrics']
            mean_path_ade = m['mean_ade']
            mean_path_median_ade = m.get('median_ade')
            mean_path_max_ade = m.get('max_ade')
            mean_path_fde = m.get('mean_fde')
            ckpt = best_round.get('checkpoint', '')
            if ckpt:
                best_checkpoint = ckpt.replace(REPO_ROOT + os.sep, '').replace(REPO_ROOT + '/', '')

    insights = []
    if baseline_ade and best_ade is not None:
        insights.append(
            f'Open-loop sample-best minADE improved from {baseline_ade:.2f} m (phase0 smoke) '
            f'to {best_ade:.2f} m (phase3 best over G samples).')
    if baseline_fde and best_fde is not None:
        insights.append(
            f'Sample-best minFDE improved from {baseline_fde:.2f} m → {best_fde:.3f} m on nuScenes mini.')
    if mean_path_ade is not None:
        insights.append(
            f'Mean-path ADE on 12 eval frames: {mean_path_ade:.2f} m mean, '
            f'{mean_path_median_ade:.2f} m median (best: {best_fit_phase}). '
            f'Outliers idx 240/280 still ~16–20 m.')
    if p4 and p4.get('last10_mean_min_ade') is not None:
        insights.append(
            f'Phase4 GT-fit: last-10% sample-best minADE {p4["last10_mean_min_ade"]:.2f} m.')
    insights.append(
        'Phased curriculum matters: phase1 warmup on 50 frames drops minADE below 1 m before full GRPO.')
    insights.append(
        'Collision reward stayed at zero on mini — collision signal is sparse; trainval needed for safety claims.')
    insights.append(
        'Negative raw KL in late training indicates policy–reference density inversion; use KL floor or lower kl_coef.')
    insights.append(
        'Only LoRA parameter tensors plus log_std train; peak VRAM was ~7.3 GiB with G=8 '
        'on the RTX 4060 Ti 16GB campaign host.')

    return {
        'baseline_min_ade_m': baseline_ade,
        'baseline_min_fde_m': baseline_fde,
        'best_min_ade_m': best_ade,
        'best_min_fde_m': best_fde,
        'best_checkpoint': best_checkpoint,
        'best_fit_phase': best_fit_phase,
        'mean_path_ade_m': mean_path_ade,
        'mean_path_median_ade_m': mean_path_median_ade,
        'mean_path_max_ade_m': mean_path_max_ade,
        'mean_path_fde_m': mean_path_fde,
        'total_iters': sum(p['iters'] for p in phases_summary),
        'insights': insights,
    }


def analyze(campaign_root: str) -> dict:
    phases_summary = []
    raw_phases = []
    for name in PHASE_ORDER:
        phase_dir = os.path.join(campaign_root, name)
        if not os.path.isdir(phase_dir):
            continue
        rows = load_jsonl(os.path.join(phase_dir, 'experiment_log.jsonl'))
        manifest = load_json(os.path.join(phase_dir, 'experiment_manifest.json'))
        summary = summarize_phase(name, rows, manifest)
        phases_summary.append(summary)
        raw_phases.append({'name': name, 'rows': rows})

    global_rows, boundaries = build_global_series(raw_phases)
    campaign = load_json(os.path.join(campaign_root, 'campaign_manifest.json'))
    fit_campaign = load_json(os.path.join(campaign_root, 'fit_campaign.json'))
    for fit_round in fit_campaign.get('rounds', []):
        checkpoint = fit_round.get('checkpoint')
        if checkpoint and os.path.isabs(checkpoint):
            fit_round['checkpoint'] = os.path.relpath(checkpoint, REPO_ROOT)

    fit_by_phase = {
        r.get('phase'): r for r in fit_campaign.get('rounds', [])
        if r.get('phase')
    }
    for phase in phases_summary:
        fit_round = fit_by_phase.get(phase['name'])
        phase['mean_path_eval_status'] = (
            'complete'
            if fit_round and fit_round.get('metrics', {}).get('status') == 'ok'
            else 'pending'
        )

    return {
        'schema': 'uniad/planner-grpo-report-data-v3',
        'generated_at_utc': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        'scope': {
            'dataset_split': 'nuScenes v1.0-mini',
            'evaluation': 'open-loop only',
            'official_trainval': False,
            'closed_loop': False,
        },
        'provenance': {
            'campaign_root': os.path.relpath(campaign_root, REPO_ROOT),
            'phase_order': PHASE_ORDER,
        },
        'dataset': 'nuScenes v1.0-mini (323 train frames)',
        'checkpoint': 'ckpts/uniad_base_e2e.pth (frozen except planner LoRA + log_std)',
        'hardware': 'NVIDIA RTX 4060 Ti 16GB, WSL2, FP32',
        'campaign': campaign,
        'fit_campaign': fit_campaign,
        'evolution_steps': EVOLUTION_STEPS,
        'phases': phases_summary,
        'global': {
            'rows': global_rows,
            'boundaries': boundaries,
        },
        'policy_audit': build_policy_audit(phases_summary),
        'conclusions': build_conclusions(phases_summary, fit_campaign),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--campaign-root',
        default='projects/work_dirs/planner_posttrain/campaign',
    )
    parser.add_argument(
        '--output',
        default='docs/planner_grpo_lora/report_data.json',
    )
    args = parser.parse_args()

    campaign_root = args.campaign_root
    if not os.path.isabs(campaign_root):
        campaign_root = os.path.join(REPO_ROOT, campaign_root)
    output = args.output
    if not os.path.isabs(output):
        output = os.path.join(REPO_ROOT, output)

    data = analyze(campaign_root)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w') as handle:
        json.dump(data, handle, indent=2)
        handle.write('\n')
    print(f'Wrote {output} ({len(data["phases"])} phases, {data["conclusions"]["total_iters"]} iters)')


if __name__ == '__main__':
    main()
