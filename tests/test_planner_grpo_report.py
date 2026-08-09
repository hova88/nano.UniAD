import json
import re
from pathlib import Path

from tools.analyze_planner_grpo_campaign import analyze
from tools.blog_visuals import source_block
from tools.render_planner_grpo_report import render_html


REPO_ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_ROOT = REPO_ROOT / 'projects/work_dirs/planner_posttrain/campaign'
WAYPOINT_PATH = REPO_ROOT / 'docs/planner_grpo_lora/waypoint_viz.json'


def _render_current_report():
    data = analyze(str(CAMPAIGN_ROOT))
    waypoint_data = json.loads(WAYPOINT_PATH.read_text())
    return data, render_html(data, waypoint_data)


def test_campaign_contract_marks_incomplete_phase_without_fit_result():
    data = analyze(str(CAMPAIGN_ROOT))
    assert data['schema'] == 'uniad/planner-grpo-report-data-v3'
    assert data['scope'] == {
        'dataset_split': 'nuScenes v1.0-mini',
        'evaluation': 'open-loop only',
        'official_trainval': False,
        'closed_loop': False,
    }
    phases = {phase['name']: phase for phase in data['phases']}
    assert len(phases) == 7
    assert phases['phase4_fit_gt']['mean_path_eval_status'] == 'complete'
    assert phases['phase6_gt_anchor']['status'] == 'incomplete'
    assert phases['phase6_gt_anchor']['mean_path_eval_status'] == 'pending'
    audit = data['policy_audit']
    assert audit['ppo_ratio_min'] == audit['ppo_ratio_max'] == 1.0
    assert audit['clip_fraction_max'] == 0.0
    assert audit['max_abs_loss_grpo'] < 1e-10


def test_code_figures_are_exact_source_blocks():
    block = source_block(
        'projects/mmdet3d_plugin/losses/grpo_loss.py',
        'compute_group_advantages',
    )
    assert block.startswith('def compute_group_advantages')
    assert 'reward.mean(dim=1, keepdim=True)' in block
    assert '# reward: [B, G]' not in block


def test_generated_report_is_english_complete_and_offline():
    _, rendered = _render_current_report()
    required_ids = (
        'motivation', 'codebase', 'theory-lora', 'theory-grpo', 'method',
        'protocol', 'phase-design', 'interactive', 'evolution', 'global',
        'phases', 'comparison', 'gt-fit', 'waypoints', 'conclusions',
        'reproduce', 'references',
    )
    for section_id in required_ids:
        assert f'<section id="{section_id}"' in rendered
    assert len(re.findall(r'id="design-phase[0-6]_', rendered)) == 7
    assert rendered.count('class="wp-figure rollout-live"') == 3
    assert rendered.count('class="narrative-spine"') == 5
    assert rendered.count('class="viz-svg concept-svg"') >= 7
    assert 'class="code-callout"' in rendered
    assert 'PYTHON · REPOSITORY SOURCE' in rendered
    assert 'Thread continues' in rendered
    assert 'mean-path evaluation pending; training status: incomplete' in rendered
    assert 'The clip never activated in this run.' in rendered
    assert 'not</em> evidence that PPO clipping caused the improvement' in rendered
    assert not re.search('[\u4e00-\u9fff]', rendered)
    assert '\\tau^\\*' not in rendered
    assert not re.search(
        r'<(?:script|link)[^>]+(?:src|href)="https://', rendered)
    assert rendered.count('data:font/woff2;base64,') >= 20


def test_metric_labels_and_interactive_payloads_stay_distinct():
    _, rendered = _render_current_report()
    assert 'Sample-best minADE (phase3)' in rendered
    assert 'Mean-path ADE (12 eval)' in rendered
    assert 'exported G-rollout minADE' in rendered
    assert 'campaign headline\n  <em>sample-best</em> metric comes from training JSONL' in rendered
    for chart_id in (
        'chart_curriculum_capacity', 'chart_curriculum_dials',
        'chart_fit_ade', 'chart_sample_ade',
    ):
        assert f'id="{chart_id}"' in rendered
    for key in ('lora', 'lora-noregret', 'grpo', 'ppo', 'uniad', 'mmdet3d', 'nuscenes', 'trl'):
        assert f'id="ref-{key}"' in rendered
        assert f'href="#ref-{key}"' in rendered
