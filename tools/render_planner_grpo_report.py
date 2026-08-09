#!/usr/bin/env python3
"""Render a Thinking-Machines-style English HTML blog for planner LoRA+GRPO."""

from __future__ import annotations

import argparse
import base64
import html
import json
import mimetypes
import os
import re
import statistics
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLOG_ASSET_ROOT = os.path.join(REPO_ROOT, 'tools', 'blog_assets')
sys.path.insert(0, REPO_ROOT)

from tools.blog_render_sections import (  # noqa: E402
    CODEBASE_DIAGRAM,
    render_codebase_table,
    render_fit_campaign_section,
    render_grpo_deep_dive_section,
    render_integration_steps,
    render_interactive_curriculum_section,
    render_lora_theory_section,
    render_phase_design_section,
    render_waypoint_section,
)
from tools.blog_visuals import (  # noqa: E402
    cite,
    narrative_spine,
    render_references,
    svg_hero_planner,
)


def esc(x):
    return html.escape(str(x)) if x is not None else '—'


def fmt(x, digits=3):
    if x is None:
        return '—'
    if isinstance(x, (int, float)):
        return f'{x:.{digits}f}'
    return esc(x)


def _sample_indices(length: int, limit: int) -> list[int]:
    if length <= limit:
        return list(range(length))
    return sorted({round(i * (length - 1) / (limit - 1)) for i in range(limit)})


def run_analysis(campaign_root, output_json):
    script = os.path.join(REPO_ROOT, 'tools', 'analyze_planner_grpo_campaign.py')
    subprocess.run(
        [sys.executable, script, '--campaign-root', campaign_root, '--output', output_json],
        check=True,
        cwd=REPO_ROOT,
    )


def load_waypoint_data(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        return json.load(handle)


def _asset_text(name: str) -> str:
    path = os.path.join(BLOG_ASSET_ROOT, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f'Missing offline blog asset: {path}. See tools/blog_assets/README.md.')
    with open(path, encoding='utf-8') as handle:
        return handle.read()


def _data_uri(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or 'application/octet-stream'
    with open(path, 'rb') as handle:
        payload = base64.b64encode(handle.read()).decode('ascii')
    return f'data:{mime};base64,{payload}'


def _inline_css_urls(css: str, asset_dir: str) -> str:
    # The KaTeX distribution lists WOFF2, WOFF, and TTF fallbacks. Modern browsers
    # only need WOFF2 here; dropping the fallbacks keeps the one-file report compact.
    css = re.sub(
        r',url\([^)]*\.(?:woff|ttf)\)\s*format\("[^"]+"\)',
        '',
        css,
    )

    def replace(match):
        raw = match.group(1).strip().strip('"\'')
        if raw.startswith('data:'):
            return match.group(0)
        path = os.path.normpath(os.path.join(asset_dir, raw))
        if not os.path.isfile(path):
            raise FileNotFoundError(f'CSS references missing offline asset: {path}')
        return f'url("{_data_uri(path)}")'
    return re.sub(r'url\(([^)]+)\)', replace, css)


def load_offline_assets() -> dict:
    katex_css = _inline_css_urls(
        _asset_text('katex/katex.min.css'),
        os.path.join(BLOG_ASSET_ROOT, 'katex'),
    )
    font_css = '''
@font-face { font-family: "Literata"; src: url("%s") format("woff2"); font-weight: 400 700; font-style: normal; font-display: swap; }
@font-face { font-family: "Source Sans 3"; src: url("%s") format("woff2"); font-weight: 400 600; font-style: normal; font-display: swap; }
@font-face { font-family: "IBM Plex Mono"; src: url("%s") format("woff2"); font-weight: 400; font-style: normal; font-display: swap; }
@font-face { font-family: "IBM Plex Mono"; src: url("%s") format("woff2"); font-weight: 500; font-style: normal; font-display: swap; }
''' % tuple(
        _data_uri(os.path.join(BLOG_ASSET_ROOT, name))
        for name in (
            'fonts/literata-latin.woff2',
            'fonts/source-sans-3-latin.woff2',
            'fonts/ibm-plex-mono-400-latin.woff2',
            'fonts/ibm-plex-mono-500-latin.woff2',
        )
    )
    return {
        'css': font_css + katex_css,
        'katex': _asset_text('katex/katex.min.js').replace('</script', '<\\/script'),
        'auto_render': _asset_text('katex/auto-render.min.js').replace('</script', '<\\/script'),
        'chart': _asset_text('chart.umd.min.js')
        .replace('//# sourceMappingURL=chart.umd.js.map', '')
        .replace('</script', '<\\/script'),
    }


def render_html(data: dict, waypoint_data: dict | None = None) -> str:
    assets = load_offline_assets()
    phases = data['phases']
    conclusions = data['conclusions']
    evolution = data['evolution_steps']
    global_rows = data['global']['rows']

    global_chart_rows = [global_rows[i] for i in _sample_indices(len(global_rows), 700)]
    chart_global = {
        'labels': [r['global_step'] for r in global_chart_rows],
        'min_ade': [r['min_ade'] for r in global_chart_rows],
        'min_fde': [r['min_fde'] for r in global_chart_rows],
        'loss': [r['loss'] for r in global_chart_rows],
        'reward': [r['reward_mean'] for r in global_chart_rows],
    }
    phase_charts = {}
    for p in phases:
        s = p['series']
        indices = _sample_indices(len(s['min_ade']), 320)
        phase_charts[p['name']] = {
            'labels': indices,
            'min_ade': [s['min_ade'][i] for i in indices],
            'min_fde': [s['min_fde'][i] for i in indices],
            'loss': [s['loss'][i] for i in indices],
            'loss_ade': [s['loss_ade'][i] for i in indices],
            'reward': [s['reward_mean'][i] for i in indices],
            'entropy': [s['entropy'][i] for i in indices],
        }

    summary_rows = ''
    for p in phases:
        summary_rows += f'''<tr>
          <td>{esc(p['meta']['title'])}</td>
          <td>{esc(p.get('status', '—'))}</td>
          <td>{p['iters']}</td>
          <td>{fmt(p['best_min_ade'])}</td>
          <td>{fmt(p['best_min_fde'])}</td>
          <td>{fmt(p['last10_mean_min_ade'])}</td>
          <td>{fmt(p['last10_mean_min_fde'])}</td>
          <td>{100 * p['kl_negative_frac']:.1f}%</td>
        </tr>'''

    protocol_rows = ''
    for p in phases:
        cfg = p.get('grpo_cfg') or {}
        protocol_rows += f'''<tr>
          <td>{esc(p['name'])}</td>
          <td>{esc(p['meta'].get('samples'))}</td>
          <td>{esc(p['meta'].get('epochs'))}</td>
          <td>{esc(cfg.get('num_samples'))}</td>
          <td>{esc(cfg.get('lora_rank'))}</td>
          <td>{esc(p.get('status'))}</td>
          <td>{esc(p['meta'].get('intent'))}</td>
        </tr>'''

    evolution_html = ''
    for step in evolution:
        changes = ''.join(f'<li>{esc(c)}</li>' for c in step.get('changes', []))
        issue = (
            f'<p class="issue"><strong>Issue:</strong> {esc(step["issue"])}</p>'
            if step.get('issue') else ''
        )
        observed = (
            f'<p class="insight"><strong>Observed:</strong> {esc(step["observed"])}</p>'
            if step.get('observed') else ''
        )
        evolution_html += f'''
        <article class="evo-card">
          <h4>{esc(step['version'])} — {esc(step['title'])}</h4>
          <ul>{changes or '<li><em>See campaign JSONL logs</em></li>'}</ul>
          {issue}{observed}
        </article>'''

    insights_html = ''.join(f'<li>{esc(i)}</li>' for i in conclusions['insights'])

    phase_sections = ''
    for p in phases:
        cfg = p['grpo_cfg']
        cfg_table = ''.join(
            f'<tr><td><code>{esc(k)}</code></td><td>{esc(v)}</td></tr>'
            for k, v in sorted(cfg.items()))
        epoch_table = ''
        for es in p.get('epoch_stats', []):
            epoch_table += f'''<tr>
              <td>{es['epoch']}</td><td>{es['iters']}</td>
              <td>{es['mean_min_ade']:.3f}</td><td>{es['mean_min_fde']:.3f}</td>
              <td>{es['mean_loss']:.3f}</td><td>{es['mean_reward']:.3f}</td>
            </tr>'''

        is_headline = ' open' if p['name'] == 'phase3_sota' else ''
        phase_sections += f'''
        <section id="{esc(p['name'])}" class="phase-block">
        <details class="phase-disclosure"{is_headline}>
          <summary>
            <span>{esc(p['meta']['title'])}</span>
            <small>{p['iters']} / {esc(p.get('expected_iters'))} iters · {esc(p.get('status'))} ·
            best minADE {fmt(p['best_min_ade'])} m</small>
          </summary>
          <div class="phase-content">
          <p class="lede">{esc(p['meta']['intent'])} · {p['meta']['samples']} samples ×
            {p['meta']['epochs']} epochs</p>
          <div class="stat-grid">
            <div class="stat"><span>Best minADE</span><strong>{fmt(p['best_min_ade'])} m</strong></div>
            <div class="stat"><span>Best minFDE</span><strong>{fmt(p['best_min_fde'])} m</strong></div>
            <div class="stat"><span>Last-10% mean minADE</span><strong>{fmt(p['last10_mean_min_ade'])} m</strong></div>
            <div class="stat"><span>KL &lt; 0 fraction</span><strong>{100 * p['kl_negative_frac']:.1f}%</strong></div>
          </div>
          <div class="chart-row">
            <canvas id="chart_{esc(p['name'])}_metrics" height="120"></canvas>
          </div>
          <div class="chart-row two">
            <canvas id="chart_{esc(p['name'])}_loss" height="100"></canvas>
            <canvas id="chart_{esc(p['name'])}_policy" height="100"></canvas>
          </div>
          <details open>
            <summary>Hyperparameters</summary>
            <table class="kv"><tbody>{cfg_table}</tbody></table>
          </details>
          {f'<details><summary>Per-epoch aggregates</summary><table class="kv"><thead><tr><th>Epoch</th><th>Iters</th><th>mean minADE</th><th>mean minFDE</th><th>mean loss</th><th>mean reward</th></tr></thead><tbody>{epoch_table}</tbody></table></details>' if epoch_table else ''}
          </div>
        </details>
        </section>'''

    waypoint_html = render_waypoint_section(waypoint_data)
    fit_html = render_fit_campaign_section(data.get('fit_campaign'), conclusions, phases)
    phase_design_html = render_phase_design_section()
    grpo_deep_html = render_grpo_deep_dive_section(
        waypoint_data, data.get('policy_audit'))
    interactive_html = render_interactive_curriculum_section(data)
    lora_theory_html = render_lora_theory_section()
    refs_html = render_references()
    codebase_table = render_codebase_table()
    integration_steps = render_integration_steps()
    hero_svg = svg_hero_planner()
    spine_freeze = narrative_spine(
        1, 'Begin with one invariant: perception stays frozen while the planner changes.')
    spine_learn = narrative_spine(
        4, 'The curriculum changes only the strength of the same three learning signals.')
    spine_deploy = narrative_spine(
        5, 'Judge the blue deterministic mean—not the luckiest purple sample.')
    mmdet_cite = cite(
        'mmdet3d',
        'OpenMMLab MMDetection3D',
        'https://github.com/open-mmlab/mmdetection3d',
    )

    sample_ade_chart = {'labels': [], 'ade_sft': [], 'ade_grpo': [], 'min_sample': []}
    sft_eval = {'mean_ade': None, 'median_ade': None, 'mean_fde': None}
    if waypoint_data and waypoint_data.get('samples'):
        sft_ades = []
        sft_fdes = []
        for rec in waypoint_data['samples']:
            sample_ade_chart['labels'].append(str(rec['sample_index']))
            sample_ade_chart['ade_sft'].append(rec['metrics']['ade_sft'])
            sample_ade_chart['ade_grpo'].append(rec['metrics']['ade_grpo_mean'])
            sample_ade_chart['min_sample'].append(rec['metrics']['min_sample_ade'])
            sft_ades.append(rec['metrics']['ade_sft'])
            sft_fdes.append(rec['metrics']['fde_sft'])
        sft_eval = {
            'mean_ade': statistics.mean(sft_ades),
            'median_ade': statistics.median(sft_ades),
            'mean_fde': statistics.mean(sft_fdes),
        }

    best_ckpt = esc(conclusions.get('best_checkpoint', 'phase3_sota/epoch_3.pth'))
    mean_path = conclusions.get('mean_path_ade_m')
    hero_mean_path = f'{mean_path:.2f} m' if mean_path is not None else '—'

    global_phase_rail = ''.join(
        f'<span style="flex:{max(1, b["end"] - b["start"] + 1)}" '
        f'title="{esc(b["phase"])}: {b["start"]}–{b["end"]}">'
        f'{esc(b["phase"].replace("phase", "P").split("_")[0])}</span>'
        for b in data['global'].get('boundaries', [])
    )

    dataset = esc(data.get('dataset', 'nuScenes v1.0-mini'))
    hardware = esc(data.get('hardware', ''))
    checkpoint = esc(data.get('checkpoint', 'ckpts/uniad_base_e2e.pth'))
    generated = esc(data.get('generated_at_utc'))

    return f'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>LoRA + GRPO Planner Post-Training — UniAD on nuScenes mini</title>
  <style>{assets['css']}</style>
  <script>{assets['katex']}</script>
  <script>{assets['auto_render']}</script>
  <script>{assets['chart']}</script>
  <style>
    :root {{
      --bg: #f7f4ef;
      --bg-elev: #fffcf7;
      --ink: #1a1714;
      --muted: #6b6560;
      --accent: #0f6b5c;
      --accent-soft: #e6f3f0;
      --warm: #c45c26;
      --rule: #e4ddd3;
      --card: #fffcf7;
      --insight-bg: #eef6f4;
      --issue-bg: #fceee8;
      --serif: "Literata", "Iowan Old Style", Georgia, serif;
      --sans: "Source Sans 3", "Helvetica Neue", sans-serif;
      --mono: "IBM Plex Mono", "SF Mono", Consolas, monospace;
      --measure: 42rem;
      --wide: 52rem;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font: 17px/1.72 var(--sans);
      -webkit-font-smoothing: antialiased;
    }}
    body::before {{ content: ""; display: block; height: 3px; background: var(--accent); }}
    header, main {{ max-width: var(--measure); margin: 0 auto; padding-inline: 24px; }}
    footer {{ max-width: var(--wide); margin: 0 auto; padding-inline: 24px; }}
    header {{
      padding-top: 72px;
      padding-bottom: 52px;
      border-bottom: 1px solid var(--rule);
      text-align: center;
    }}
    .brand {{
      font: 600 0.78rem/1 var(--sans);
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--accent);
      margin: 0 0 24px;
    }}
    .project-links {{ display: flex; justify-content: center; gap: 9px; margin: -10px 0 28px; font: 500 .76rem/1.4 var(--mono); }}
    .project-links a {{ color: var(--muted); text-decoration: none; border-bottom: 1px solid var(--rule); }}
    .project-links a:hover {{ color: var(--accent); border-color: var(--accent); }}
    .project-links span {{ color: var(--rule); }}
    h1 {{
      font: 600 3.25rem/1.08 var(--serif);
      margin: 0 auto 20px;
      letter-spacing: -0.035em;
      max-width: 15ch;
      text-wrap: balance;
    }}
    h2 {{
      font: 600 1.8rem/1.28 var(--serif);
      margin: 88px 0 20px;
      letter-spacing: -0.02em;
      max-width: var(--measure);
      text-wrap: balance;
    }}
    h3 {{
      font: 600 1.2rem/1.35 var(--serif);
      margin: 40px 0 12px;
    }}
    h4 {{ font: 600 1rem/1.4 var(--sans); margin: 0 0 8px; }}
    .subtitle {{
      color: var(--muted);
      max-width: var(--measure);
      font: 400 1.18rem/1.6 var(--serif);
      font-style: italic;
      margin: 0 auto;
      text-wrap: balance;
    }}
    .meta {{ color: var(--muted); font-size: 0.78rem; line-height: 1.45; margin: 20px auto 0; max-width: 60ch; }}
    main {{ padding-bottom: 96px; counter-reset: figure; }}
    main > section > p,
    main > section > ul,
    main > section > ol,
    main > section > table,
    .lede {{ max-width: var(--measure); }}
    p {{ margin: 0 0 1.35em; }}
    a {{ color: var(--accent); text-underline-offset: 2px; }}
    .lede {{ color: var(--muted); font-size: 0.98rem; }}
    nav.toc {{
      border-block: 1px solid var(--rule);
      padding: 16px 0;
      margin: 36px 0 0;
      font-size: 0.78rem;
      line-height: 1.35;
    }}
    nav.toc strong {{
      font: 600 0.75rem/1 var(--sans);
      letter-spacing: 0.12em;
      text-transform: uppercase;
      color: var(--muted);
    }}
    nav.toc ol {{ columns: 2; column-gap: 24px; margin: 12px 0 0; padding-left: 1.2em; }}
    nav.toc li {{ break-inside: avoid; margin: 0 0 7px; }}
    nav.toc a {{ color: var(--muted); text-decoration: none; }}
    nav.toc a:hover {{ color: var(--accent); }}
    nav.toc a.is-active {{ color: var(--ink); font-weight: 600; }}
    pre, code {{ font-family: var(--mono); font-size: 0.84em; }}
    code {{ background: rgba(26,23,20,0.05); padding: 0.1em 0.35em; border-radius: 3px; }}
    pre {{
      background: #1f1c19;
      color: #f5f0e8;
      padding: 18px 20px;
      border-radius: 2px;
      overflow-x: auto;
      line-height: 1.55;
    }}
    pre code {{ background: none; padding: 0; color: inherit; }}
    pre.diagram {{
      background: var(--card);
      color: var(--ink);
      border: 1px solid var(--rule);
      font-size: 0.78em;
    }}
    .code-fig, .viz-fig {{
      margin-top: 34px;
      margin-bottom: 42px;
      counter-increment: figure;
    }}
    .code-fig {{
      border: 1px solid var(--rule);
      border-radius: 2px;
      overflow: hidden;
      background: #1f1c19;
      box-shadow: 0 14px 34px rgba(26,23,20,0.09);
    }}
    .code-chrome {{
      display: flex;
      gap: 10px;
      align-items: center;
      padding: 10px 16px;
      background: #2a2622;
      color: #c4b8a8;
      font: 500 0.72rem/1 var(--mono);
      letter-spacing: 0.02em;
      border-bottom: 1px solid #3a342e;
    }}
    .window-dots {{ display: flex; gap: 5px; margin-right: 3px; }}
    .window-dots i {{ width: 7px; height: 7px; border-radius: 50%; background: #5c554e; }}
    .window-dots i:nth-child(2) {{ background: #81776d; }}
    .window-dots i:nth-child(3) {{ background: var(--accent); }}
    .code-path {{ color: #ddd2c4; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }}
    .code-language {{
      margin-left: auto;
      flex: none;
      color: #8e8378;
      font-size: 0.61rem;
      letter-spacing: .09em;
    }}
    .code-scroll {{
      overflow-x: auto;
      padding: 15px 0 18px;
      background:
        radial-gradient(circle at 94% 8%, rgba(15,107,92,.14), transparent 24%),
        #1f1c19;
    }}
    .code-scroll > code {{ display: table; min-width: 100%; font-size: .74rem; line-height: 1.62; }}
    .code-row {{
      display: grid;
      grid-template-columns: 42px minmax(max-content, 1fr) 158px;
      min-height: 1.62em;
      padding-right: 12px;
      border-left: 2px solid transparent;
    }}
    .line-no {{ color: #625b54; user-select: none; text-align: right; padding-right: 13px; }}
    .line-source {{ white-space: pre; color: #e8e0d6; padding-right: 18px; }}
    .code-callout {{
      align-self: center;
      color: #bdb2a6;
      border-left: 1px solid #5b534c;
      padding-left: 10px;
      font: 500 .62rem/1.35 var(--sans);
      letter-spacing: .02em;
      white-space: normal;
    }}
    .focus-line {{ background: linear-gradient(90deg, transparent, rgba(255,255,255,.035)); }}
    .focus-teal {{ border-left-color: #44b9a6; }}
    .focus-copper {{ border-left-color: #ef8a55; }}
    .focus-purple {{ border-left-color: #a78bfa; }}
    .focus-blue {{ border-left-color: #60a5fa; }}
    .focus-slate {{ border-left-color: #a8a29e; }}
    .syn-keyword {{ color: #f0a879; }}
    .syn-string {{ color: #a7d7c9; }}
    .syn-number {{ color: #d6b6f5; }}
    .syn-comment {{ color: #817970; font-style: italic; }}
    .syn-op {{ color: #a9a19a; }}
    .syn-builtin {{ color: #7fc7e6; }}
    .concept-svg .sv-kicker {{ font: 600 10px var(--sans); letter-spacing: 1.2px; fill: #746c65; }}
    .concept-svg .sv-title {{ font: 600 16px var(--serif); fill: var(--ink); }}
    .concept-svg .sv-label {{ font: 600 11px var(--sans); fill: var(--ink); }}
    .concept-svg .sv-note {{ font: 11px var(--sans); fill: #746c65; }}
    .concept-svg .sv-mono {{ font: 10px var(--mono); fill: #746c65; }}
    .concept-svg .sv-math {{ font: 600 15px var(--serif); fill: var(--ink); }}
    .narrative-spine {{
      width: min(var(--wide), calc(100vw - 40px));
      margin: 78px 0 26px 50%;
      transform: translateX(-50%);
      border-block: 1px solid var(--rule);
      padding: 14px 0 12px;
    }}
    .narrative-spine + h2 {{ margin-top: 30px; }}
    .narrative-spine ol {{ display: grid; grid-template-columns: repeat(5,1fr); list-style: none; margin: 0; padding: 0; }}
    .narrative-spine li {{ position: relative; display: grid; grid-template-columns: auto 1fr; column-gap: 8px; padding: 0 12px; color: #9b938b; }}
    .narrative-spine li:not(:last-child)::after {{ content: ""; position: absolute; right: -2px; top: 12px; width: 8px; height: 1px; background: var(--rule); }}
    .narrative-spine li > span {{ grid-row: 1 / 3; font: 500 .62rem/1.4 var(--mono); padding-top: 2px; }}
    .narrative-spine strong {{ font: 600 .74rem/1.2 var(--sans); letter-spacing: .06em; text-transform: uppercase; }}
    .narrative-spine small {{ font: .7rem/1.25 var(--sans); }}
    .narrative-spine .is-done {{ color: var(--accent); opacity: .64; }}
    .narrative-spine .is-active {{ color: var(--ink); }}
    .narrative-spine .is-active > span {{ color: var(--warm); }}
    .narrative-spine > p {{ margin: 10px 12px 0; color: var(--muted); font: italic .82rem/1.4 var(--serif); }}
    .code-fig figcaption, .viz-fig figcaption {{
      font-size: 0.88rem;
      color: var(--muted);
      padding: 12px 4px 0;
      line-height: 1.5;
      max-width: var(--measure);
    }}
    .code-fig figcaption::before, .viz-fig figcaption::before {{ content: "Figure " counter(figure) ". "; color: var(--ink); font-weight: 600; }}
    .code-fig figcaption {{
      background: var(--bg);
      margin: 0;
      padding: 12px 16px 14px;
      border-top: 1px solid var(--rule);
      max-width: none;
      width: 100%;
    }}
    .viz-fig {{
      background: transparent;
      border: 0;
      padding: 0;
    }}
    .viz-svg, .wp-svg {{ width: 100%; height: auto; display: block; }}
    .rollout-gallery {{ margin: 8px 0 28px; }}
    .viz-lead {{ max-width: var(--measure); color: var(--muted); font-size: 0.98rem; }}
    .pill {{
      display: inline-block;
      margin-left: 8px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      background: var(--accent-soft);
      color: var(--accent);
      vertical-align: middle;
    }}
    .cite {{
      font-size: 0.78em;
      vertical-align: super;
      font-weight: 600;
      margin-left: 1px;
    }}
    .cite a {{ color: var(--warm); text-decoration: none; }}
    .cite a:hover {{ text-decoration: underline; }}
    ol.refs {{ padding-left: 1.2em; max-width: var(--measure); font-size: 0.95rem; }}
    ol.refs li {{ margin-bottom: 0.7em; }}
    table.kv {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 18px; margin-bottom: 34px; }}
    table.kv th, table.kv td {{ border-bottom: 1px solid var(--rule); padding: 10px 12px; text-align: left; }}
    table.kv th {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
    .tag {{ font-size: 0.7rem; font-weight: 600; padding: 2px 7px; border-radius: 2px; text-transform: uppercase; }}
    .tag-new {{ background: #d8f3e7; color: #0f5c45; }}
    .tag-mod {{ background: #fde8d8; color: #9a3f12; }}
    .tag-unchanged {{ background: #eeeae3; color: #57534e; }}
    .stat-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); border-block: 1px solid var(--rule); margin: 28px 0; }}
    .stat {{
      background: transparent;
      border-right: 1px solid var(--rule);
      padding: 15px 16px;
    }}
    .stat:last-child {{ border-right: 0; }}
    .stat span {{
      display: block;
      font-size: 0.72rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.06em;
      margin-bottom: 6px;
    }}
    .stat strong {{ font: 600 1.35rem/1.2 var(--serif); }}
    .hero-stats {{ display: grid; grid-template-columns: repeat(3, 1fr); border-block: 1px solid var(--rule); margin: 30px 0 0; text-align: left; }}
    .hero-stats .stat strong {{ color: var(--accent); }}
    .hero-figure {{ width: min(var(--wide), calc(100vw - 32px)); margin: 38px 0 12px 50%; transform: translateX(-50%); }}
    .hero-svg {{ width: 100%; height: auto; display: block; }}
    .hero-svg .hero-label {{ font: 600 10px var(--sans); letter-spacing: 1.4px; fill: var(--ink); }}
    .hero-svg .hero-note {{ font: 12px var(--serif); fill: var(--muted); }}
    .hero-svg .hero-math {{ font: 600 18px var(--serif); fill: var(--ink); }}
    .chart-row {{
      background: var(--card);
      border: 1px solid var(--rule);
      border-radius: 2px;
      padding: 18px;
      margin: 18px 0;
      min-width: 0;
      overflow: hidden;
    }}
    .chart-row.two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .chart-row.two > * {{ min-width: 0; }}
    .chart-row canvas {{ display: block; width: 100% !important; max-width: 100% !important; }}
    .phase-rail {{ display: flex; width: 100%; height: 24px; margin: 26px 0 8px; gap: 2px; }}
    .phase-rail span {{ min-width: 3px; overflow: hidden; padding: 4px 5px; background: var(--rule); color: var(--muted); font: 600 0.62rem/1 var(--mono); }}
    .phase-rail span:nth-child(4) {{ background: #cfe4df; color: var(--accent); }}
    .phase-rail span:nth-child(n+5) {{ background: #f1dacc; color: #8f431f; }}
    .wp-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 18px; margin: 28px 0; }}
    .wp-figure {{
      margin: 0;
      background: var(--card);
      border: 1px solid var(--rule);
      border-radius: 2px;
      padding: 12px;
    }}
    .wp-figure figcaption {{ font-size: 0.82rem; color: var(--muted); margin-top: 8px; }}
    .evo-card {{
      background: transparent;
      border-top: 1px solid var(--rule);
      padding: 24px 0 10px;
      margin: 0;
    }}
    .phase-design {{ position: relative; padding-left: 28px; }}
    .phase-design::before {{ content: ""; position: absolute; left: 3px; top: 31px; bottom: -1px; width: 1px; background: var(--rule); }}
    .phase-design::after {{ content: ""; position: absolute; left: 0; top: 35px; width: 7px; height: 7px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 0 5px var(--bg); }}
    .phase-handoff {{ display: grid; grid-template-columns: 92px 1fr; gap: 12px; border-top: 1px dashed var(--rule); padding-top: 14px; color: var(--muted); font: italic .86rem/1.5 var(--serif); }}
    .phase-handoff span {{ color: var(--warm); font: 600 .64rem/1.6 var(--mono); letter-spacing: .07em; text-transform: uppercase; }}
    .issue, .insight {{ background: transparent; padding: 2px 0 2px 14px; border-radius: 0; font-size: 0.92rem; }}
    .issue {{ border-left: 2px solid var(--warm); }}
    .insight {{ border-left: 2px solid var(--accent); }}
    .callout {{
      border-left: 3px solid var(--accent);
      padding: 14px 18px;
      background: var(--accent-soft);
      margin: 28px 0;
      max-width: var(--measure);
    }}
    .phase-block {{ border-top: 1px solid var(--rule); margin: 0; }}
    .phase-disclosure > summary {{ cursor: pointer; list-style: none; padding: 21px 0; display: grid; grid-template-columns: 1fr auto; gap: 20px; align-items: baseline; }}
    .phase-disclosure > summary::-webkit-details-marker {{ display: none; }}
    .phase-disclosure > summary span {{ font: 600 1.05rem/1.35 var(--serif); }}
    .phase-disclosure > summary small {{ color: var(--muted); font: 0.72rem/1.4 var(--mono); text-align: right; }}
    .phase-disclosure > summary span::before {{ content: "+"; display: inline-block; width: 1.3em; color: var(--accent); font-family: var(--mono); }}
    .phase-disclosure[open] > summary span::before {{ content: "−"; }}
    .phase-content {{ padding: 0 0 38px; }}
    .metric-definitions {{ display: grid; grid-template-columns: 1fr 1fr; gap: 28px; border-block: 1px solid var(--rule); margin: 30px 0; padding: 22px 0 4px; }}
    .metric-definitions h3 {{ margin: 0 0 7px; font: 600 0.78rem/1.3 var(--sans); letter-spacing: .08em; text-transform: uppercase; color: var(--accent); }}
    .metric-definitions p {{ font-size: 0.92rem; color: var(--muted); }}
    .scope-note {{ border-left: 2px solid var(--warm); padding-left: 16px; color: var(--muted); font-size: 0.92rem; }}
    .section-bridge {{
      margin: 42px 0 0;
      padding-top: 14px;
      border-top: 1px solid var(--rule);
      color: var(--muted);
      font: italic .93rem/1.55 var(--serif);
    }}
    .section-bridge span {{
      display: block;
      margin-bottom: 5px;
      color: var(--accent);
      font: 600 .66rem/1 var(--mono);
      letter-spacing: .09em;
      text-transform: uppercase;
    }}
    .method-audit {{ width: min(var(--wide), calc(100vw - 40px)); margin: 38px 0 44px 50%; transform: translateX(-50%); border-block: 1px solid var(--warm); padding: 24px 0 8px; }}
    .method-audit .audit-eyebrow {{ color: var(--warm); font: 600 0.7rem/1 var(--mono); letter-spacing: .08em; text-transform: uppercase; margin-bottom: 10px; }}
    .method-audit h4 {{ font: 600 1.25rem/1.35 var(--serif); margin-bottom: 18px; }}
    .method-audit > p, .method-audit > h4 {{ max-width: var(--measure); margin-left: auto; margin-right: auto; }}
    .audit-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); border-block: 1px solid var(--rule); margin: 18px 0 24px; }}
    .audit-grid div {{ padding: 13px 16px; border-right: 1px solid var(--rule); }}
    .audit-grid div:last-child {{ border-right: 0; }}
    .audit-grid span {{ display: block; color: var(--muted); font: 0.68rem/1.3 var(--mono); text-transform: uppercase; }}
    .audit-grid strong {{ display: block; margin-top: 5px; font: 600 1.1rem/1.2 var(--serif); }}
    .wide-block,
    .code-fig, .viz-fig, .chart-row, .wp-grid, pre.diagram, table.kv {{
      width: min(var(--wide), calc(100vw - 40px));
      max-width: none;
      margin-left: 50%;
      transform: translateX(-50%);
    }}
    details table.kv {{ margin-left: 50%; }}
    @media (min-width: 1180px) {{
      nav.toc {{ position: fixed; z-index: 4; top: 86px; left: max(22px, calc(50vw - 35rem)); width: 180px; max-height: calc(100vh - 120px); overflow-y: auto; border: 0; margin: 0; padding: 0 10px 0 0; }}
      nav.toc ol {{ columns: 1; padding-left: 0; list-style: none; }}
      nav.toc li {{ margin-bottom: 9px; }}
    }}
    @media (max-width: 720px) {{
      body {{ font-size: 16px; }}
      header {{ padding-top: 48px; }}
      h1 {{ font-size: 2.35rem; }}
      h2 {{ margin-top: 68px; font-size: 1.55rem; }}
      nav.toc ol {{ columns: 1; max-height: 190px; overflow-y: auto; }}
      .chart-row.two, .hero-stats, .metric-definitions, .audit-grid {{ grid-template-columns: 1fr; }}
      .hero-stats .stat, .stat-grid .stat {{ border-right: 0; border-bottom: 1px solid var(--rule); }}
      .audit-grid div {{ border-right: 0; border-bottom: 1px solid var(--rule); }}
      .hero-stats .stat:last-child, .stat-grid .stat:last-child {{ border-bottom: 0; }}
      .phase-disclosure > summary {{ grid-template-columns: 1fr; gap: 7px; }}
      .phase-disclosure > summary small {{ text-align: left; padding-left: 1.3em; }}
      .code-language {{ display: none; }}
      .code-row {{ grid-template-columns: 34px minmax(max-content, 1fr); }}
      .code-callout {{ display: none; }}
      .viz-fig {{ overflow-x: auto; overscroll-behavior-inline: contain; }}
      .viz-fig .concept-svg {{ width: 640px; max-width: none; }}
      .narrative-spine ol {{ grid-template-columns: repeat(5, 1fr); }}
      .narrative-spine li {{ display: block; padding: 0 5px; text-align: center; }}
      .narrative-spine li small {{ display: none; }}
      .narrative-spine li > span {{ display: block; }}
      table.kv {{ display: block; width: calc(100vw - 40px); max-width: calc(100vw - 40px); overflow-x: auto; }}
    }}
    footer {{
      border-top: 1px solid var(--rule);
      padding: 28px 32px 64px;
      color: var(--muted);
      font-size: 0.88rem;
    }}
    .katex {{ font-size: 1.06em; }}
    .katex-display {{ max-width: 100%; overflow-x: auto; overflow-y: hidden; padding-bottom: 4px; }}
    :not(pre) > code {{ overflow-wrap: anywhere; }}
    ol.steps li {{ margin-bottom: 0.65em; }}
  </style>
</head>
<body>
<header id="top">
  <p class="brand">UniAD · Planner Post-Training</p>
  <div class="project-links"><a href="https://github.com/hova88/nano.UniAD">GitHub repository</a><span>·</span><a href="https://hova88.github.io/">Hova's blog</a></div>
  <h1>Post-Training the UniAD Planner with LoRA and GRPO</h1>
  <p class="subtitle">A planner-only migration, seven-phase curriculum, and a close look at the gap between
  finding one good sampled future and deploying the policy mean.</p>
  <figure class="hero-figure">{hero_svg}</figure>
  <p class="meta">{dataset} · Checkpoint: {checkpoint} · {hardware} ·
    {conclusions['total_iters']} total iterations · Generated {generated}</p>
  <div class="hero-stats">
    <div class="stat"><span>Sample-best minADE (phase3)</span><strong>{fmt(conclusions['best_min_ade_m'], 2)} m</strong></div>
    <div class="stat"><span>Mean-path ADE (12 eval)</span><strong>{hero_mean_path}</strong></div>
    <div class="stat"><span>Best minFDE (phase3)</span><strong>{fmt(conclusions['best_min_fde_m'], 3)} m</strong></div>
  </div>
</header>

<main>
<nav class="toc">
  <strong>Contents</strong>
  <ol>
    <li><a href="#motivation">The driving question</a></li>
    <li><a href="#codebase">Preserve the default path</a></li>
    <li><a href="#theory-lora">Adapt with LoRA</a></li>
    <li><a href="#theory-grpo">Explore with GRPO</a></li>
    <li><a href="#method">Follow one batch</a></li>
    <li><a href="#protocol">Design the curriculum</a></li>
    <li><a href="#phase-design">Ask one question per phase</a></li>
    <li><a href="#interactive">Allocate training signals</a></li>
    <li><a href="#evolution">Learn from evidence</a></li>
    <li><a href="#global">Read the full trace</a></li>
    <li><a href="#phases">Inspect each phase</a></li>
    <li><a href="#comparison">Measure the right path</a></li>
    <li><a href="#gt-fit">Chase deployment μ</a></li>
    <li><a href="#waypoints">Inspect every waypoint</a></li>
    <li><a href="#conclusions">Defend the claim</a></li>
    <li><a href="#reproduce">Reproduce</a></li>
    <li><a href="#references">References</a></li>
  </ol>
</nav>

<section id="motivation">
  {spine_freeze}
  <h2>1. One question drives the whole experiment</h2>
  <p>UniAD unifies perception, prediction, occupancy, and planning in one BEV-centric model. After stage-2
  end-to-end training, the planning head outputs six future ego waypoints — but the objective is primarily
  supervised L2 / ADE. That leaves little room to optimize comfort, collision avoidance, or multi-modal
  uncertainty without expensive full-model fine-tuning.</p>
  <p>Following the spirit of Thinking Machines' LoRA work, we freeze the entire UniAD backbone and post-train
  only low-rank adapters plus a small Gaussian policy head on the planner. GRPO (group-relative policy
  optimization) lets us sample multiple waypoint trajectories per frame and reinforce the best ones relative
  to the group — without re-running the frozen perception stack.</p>
  <p><strong>The throughline is simple:</strong> preserve the scene representation, introduce the smallest
  trainable policy correction, branch it into candidate futures, learn from their relative quality, and
  finally judge the one deterministic path that deployment will use.</p>
  <p>The experiment revealed a distinction that is easy to lose in a training dashboard. GRPO can move
  probability mass toward a good future without moving the center of the distribution by the same amount.
  A purple rollout can nearly touch the expert path while the blue trajectory actually shipped at inference
  remains several meters away. The curriculum after phase 3 is an attempt to close precisely that gap.</p>
  <div class="metric-definitions">
    <div><h3>Sample-best</h3><p>$\\mathbb{{E}}_b[\\min_g\\mathrm{{ADE}}_{{b,g}}]$ from training JSONL.
    It measures whether one of $G$ stochastic rollouts found a good future.</p></div>
    <div><h3>Mean-path</h3><p>$\\mathrm{{ADE}}(\\mathrm{{cumsum}}(\\mu),\\tau^{{\\star}})$ on 12 fixed frames.
    It measures the deterministic blue path used at deployment.</p></div>
  </div>
  <div class="scope-note">
    <strong>Scope.</strong> All numbers below are <em>open-loop</em> metrics on nuScenes v1.0-mini
    (sample-best minADE/minFDE over G stochastic trajectories during training logs, and mean-path ADE in
    waypoint plots). This is <strong>not</strong> the official nuScenes planning benchmark on trainval.
  </div>
  <p class="section-bridge"><span>Thread continues</span>To change only the planner, the codebase needs an
  explicit boundary between frozen scene understanding and trainable future selection.</p>
</section>

<section id="codebase">
  <h2>2. Preserve the invariant: fork only the planner path</h2>
  <p>We kept the default UniAD training path intact. GRPO post-training is an opt-in fork activated by config
  (<code>PlanningHeadGRPO</code>, <code>planner_posttrain_only=True</code>). No changes to
  <code>PlanningHeadSingleMode</code> or stage-2 configs unless you explicitly switch. The integration follows
  the repository’s MMDetection3D registry and config conventions {mmdet_cite}.</p>
  {CODEBASE_DIAGRAM}
  <h3>File-by-file inventory</h3>
  {codebase_table}
  <h3>Integration checklist</h3>
  {integration_steps}
  <h3>Design constraints we preserved</h3>
  <ul>
    <li><strong>Frozen backbone:</strong> track, map, motion, occupancy run under <code>torch.no_grad()</code>.</li>
    <li><strong>Reference policy = SFT:</strong> LoRA disabled → identical to <code>uniad_base_e2e.pth</code> planner.</li>
    <li><strong>BEV adapter:</strong> stays in the forward path, frozen, no LoRA (matches reference).</li>
    <li><strong>Inference default:</strong> deterministic mean waypoints (cumsum of μ), not stochastic samples.</li>
    <li><strong>Trainable state:</strong> LoRA matrices plus <code>log_std</code> only; peak VRAM ~7.3 GiB (G=8, FP32, 4060 Ti).</li>
  </ul>
  <p class="section-bridge"><span>Thread continues</span>The boundary is safe. Now we need to understand
  the exact shape of the small correction allowed to cross it.</p>
</section>

{lora_theory_html}

{grpo_deep_html}

<section id="method">
  <h2>5. Follow one batch through the actual implementation</h2>
  <pre>UniAD (frozen) ──no_grad──► track / motion ──► bev_embed, sdc_traj_query, sdc_track_query, command
                                                      │
PlanningHeadGRPO ◄────────────────────────────────────┘
  mlp_fuser [LoRA] → TransformerDecoder [LoRA] → reg_branch [LoRA] → μ, log_std
  train: sample G increments → PlannerReward → GRPO + KL + aux ADE
  ref:   same forward, LoRA off → KL anchor
  test:  sdc_traj = cumsum(μ)   # deterministic waypoints</pre>
  <p>When <code>planner_posttrain_only=True</code>, every parameter is frozen except LoRA matrices and
  <code>log_std</code>. All non-planning loss weights are zeroed in config.</p>
  <p class="section-bridge"><span>Thread continues</span>One batch now has a complete learning circuit.
  The curriculum decides which part of that circuit dominates at each stage.</p>
</section>

<section id="protocol">
  {spine_learn}
  <h2>6. A curriculum organized around one metric gap</h2>
  <p>Multi-phase curriculum on nuScenes mini, then GT-fit iterations (phase4–6) targeting mean-path alignment.</p>
  <table class="kv">
    <thead><tr><th>Phase</th><th>Train samples</th><th>Epochs</th><th>G</th><th>LoRA rank</th><th>Status</th><th>Goal</th></tr></thead>
    <tbody>{protocol_rows}</tbody>
  </table>
  <table class="kv">
    <thead><tr><th>Phase</th><th>Status</th><th>Iters</th><th>Best minADE</th><th>Best minFDE</th>
      <th>Last10% minADE</th><th>Last10% minFDE</th><th>KL&lt;0 ratio</th></tr></thead>
    <tbody>{summary_rows}</tbody>
  </table>
  <p class="lede">Best mean-path checkpoint: <code>{best_ckpt}</code></p>
</section>

{phase_design_html}

{interactive_html}

<section id="evolution">
  <h2>7. What the implementation learned from the evidence</h2>
  <p>Chronological changes and what we observed on mini:</p>
  {evolution_html}
</section>

<section id="global">
  <h2>8. The complete training trace ({conclusions['total_iters']} iterations)</h2>
  <p>The rail marks curriculum boundaries; the curves are uniformly downsampled for display while
  epoch tables and <code>report_data.json</code> retain the full series.</p>
  <div class="phase-rail" aria-label="Campaign phase boundaries">{global_phase_rail}</div>
  <div class="chart-row"><canvas id="chart_global" height="140"></canvas></div>
  <div class="chart-row two">
    <canvas id="chart_global_loss" height="100"></canvas>
    <canvas id="chart_global_reward" height="100"></canvas>
  </div>
</section>

<section id="phases">
  <h2>9. Open the trace, phase by phase</h2>
  {phase_sections}
</section>

<section id="comparison">
  {spine_deploy}
  <h2>10. The result depends on which path you measure</h2>
  <table class="kv">
    <thead><tr><th>Metric</th><th>Frozen SFT mean path (12 eval)</th><th>Phase3 sample-best (training JSONL)</th><th>Phase4 GT-fit mean path (12 eval)</th></tr></thead>
    <tbody>
      <tr>
        <td>ADE</td>
        <td>{fmt(sft_eval['mean_ade'], 2)} m mean · {fmt(sft_eval['median_ade'], 2)} m median</td>
        <td>{fmt(conclusions['best_min_ade_m'], 2)} m</td>
        <td>{hero_mean_path} mean · {fmt(conclusions.get('mean_path_median_ade_m'), 2)} m median</td>
      </tr>
      <tr>
        <td>FDE</td>
        <td>{fmt(sft_eval['mean_fde'], 2)} m mean</td>
        <td>{fmt(conclusions['best_min_fde_m'], 3)} m</td>
        <td>{fmt(conclusions.get('mean_path_fde_m'), 2)} m mean</td>
      </tr>
      <tr>
        <td>Best checkpoint</td>
        <td><code>uniad_base_e2e.pth</code></td>
        <td><code>phase3_sota/epoch_3.pth</code></td>
        <td><code>{best_ckpt}</code></td>
      </tr>
    </tbody>
  </table>
  <p>Columns are intentionally labeled by statistic: sample-best training minima are not directly comparable
  to deterministic mean-path averages. The table keeps both because the gap is the central campaign finding.</p>
</section>

{fit_html}

{waypoint_html}

<section id="conclusions">
  <h2>12. What the blue path lets us conclude</h2>
  <ul>{insights_html}</ul>
  <div class="callout">
    <strong>Claims we can defend on mini:</strong>
    <ul>
      <li>The frozen-backbone planner-only recipe runs on a single 16 GB GPU with G=8.</li>
      <li>Observed sample-best minFDE fell from {fmt(conclusions['baseline_min_fde_m'], 2)} m to {fmt(conclusions['best_min_fde_m'], 3)} m.</li>
      <li>The staged curriculum changed both sampled and mean-path metrics, but the logs do not isolate
        a causal contribution from PPO clipping.</li>
      <li>Default UniAD stage-2 path remains unchanged when GRPO configs are not used.</li>
    </ul>
    <strong>Not yet claimed:</strong> trainval planning SOTA, closed-loop collision rate, alignment with VAD/STP3 official metrics.
  </div>
  <h3>Roadmap</h3>
  <ol>
    <li>Make the policy update strict: cache a behavior-policy snapshot, detach actions / advantages,
      and replay multiple updates so $r$ can move and clipping can activate.</li>
    <li>Add a KL floor or adaptive $\\beta$ when raw KL goes negative (policy denser than reference).</li>
    <li>Run nuScenes trainval and report L2 @ 3 s and collision rate with official eval scripts.</li>
    <li>Hard-example mining for idx 240 / 280, then export LoRA-only deployment weights.</li>
  </ol>
</section>

<section id="reproduce">
  <h2>13. Reproduce</h2>
  <pre>cd UniAD
# Full campaign + GT-fit iterations
/root/miniconda3/envs/uniad2.0/bin/python tools/run_planner_grpo_experiments.py \\
  --work-root projects/work_dirs/planner_posttrain/campaign --gpu 0
/root/miniconda3/envs/uniad2.0/bin/python tools/run_grpo_until_fit.py --gpu 0

# Aggregate metrics + render blog
/root/miniconda3/envs/uniad2.0/bin/python tools/analyze_planner_grpo_campaign.py
/root/miniconda3/envs/uniad2.0/bin/python tools/export_planner_waypoints.py \\
  --grpo-checkpoint projects/work_dirs/planner_posttrain/campaign/phase4_fit_gt/epoch_5.pth
/root/miniconda3/envs/uniad2.0/bin/python tools/render_planner_grpo_report.py

# Serve (WSL → Windows browser)
cd docs/planner_grpo_lora && python -m http.server 8765 --bind 0.0.0.0
# Open http://localhost:8765/index.html</pre>
</section>

{refs_html}
</main>

<footer>
  UniAD planner LoRA+GRPO · nuScenes v1.0-mini · evidence:
  <code>projects/work_dirs/planner_posttrain/campaign/</code>
</footer>

<script>
renderMathInElement(document.body, {{
  delimiters: [
    {{left: '$$', right: '$$', display: true}},
    {{left: '$', right: '$', display: false}}
  ],
  throwOnError: false
}});
const chartGlobal = {json.dumps(chart_global)};
const phaseCharts = {json.dumps(phase_charts)};
const sampleAde = {json.dumps(sample_ade_chart)};
const curriculumEl = document.getElementById('curriculum-data');
const curriculum = curriculumEl ? JSON.parse(curriculumEl.textContent) : null;

const ink = '#1a1714';
const accent = '#0f6b5c';
const warm = '#c45c26';
const slate = '#64748b';
const rule = '#e4ddd3';
Chart.defaults.color = '#6b6560';
Chart.defaults.font.family = '"Source Sans 3", sans-serif';
Chart.defaults.animation = false;

function makeLineChart(canvasId, labels, datasets, xTitle='iteration') {{
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;
  return new Chart(ctx, {{
    type: 'line',
    data: {{ labels, datasets }},
    options: {{
      maintainAspectRatio: true,
      responsive: true, interaction: {{ mode: 'index', intersect: false }},
      plugins: {{ legend: {{ position: 'bottom', labels: {{ boxWidth: 10, usePointStyle: true, pointStyle: 'line' }} }} }},
      scales: {{
        x: {{ grid: {{ display: false }}, ticks: {{ maxTicksLimit: 8 }}, title: {{ display: !!xTitle, text: xTitle }} }},
        y: {{ grid: {{ color: rule }}, ticks: {{ maxTicksLimit: 6 }} }}
      }}
    }}
  }});
}}

function makeBarChart(canvasId, labels, datasets, xTitle='') {{
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;
  return new Chart(ctx, {{
    type: 'bar',
    data: {{ labels, datasets }},
    options: {{
      responsive: true, interaction: {{ mode: 'index', intersect: false }},
      plugins: {{ legend: {{ position: 'bottom', labels: {{ boxWidth: 10 }} }} }},
      scales: {{
        x: {{ grid: {{ display: false }}, title: {{ display: !!xTitle, text: xTitle }}, stacked: false }},
        y: {{ beginAtZero: true, grid: {{ color: rule }}, ticks: {{ maxTicksLimit: 6 }} }}
      }}
    }}
  }});
}}

makeLineChart('chart_global', chartGlobal.labels, [
  {{ label: 'minADE (m)', data: chartGlobal.min_ade, borderColor: '#0f6b5c', tension: 0.15, pointRadius: 0 }},
  {{ label: 'minFDE (m)', data: chartGlobal.min_fde, borderColor: '#c45c26', tension: 0.15, pointRadius: 0 }},
]);
makeLineChart('chart_global_loss', chartGlobal.labels, [
  {{ label: 'loss', data: chartGlobal.loss, borderColor: '#b91c1c', tension: 0.15, pointRadius: 0 }},
]);
makeLineChart('chart_global_reward', chartGlobal.labels, [
  {{ label: 'reward_mean', data: chartGlobal.reward, borderColor: '#0f766e', tension: 0.15, pointRadius: 0 }},
]);

Object.entries(phaseCharts).forEach(([name, d]) => {{
  makeLineChart(`chart_${{name}}_metrics`, d.labels, [
    {{ label: 'minADE', data: d.min_ade, borderColor: '#0f6b5c', tension: 0.2, pointRadius: 0 }},
    {{ label: 'minFDE', data: d.min_fde, borderColor: '#c45c26', tension: 0.2, pointRadius: 0 }},
  ]);
  makeLineChart(`chart_${{name}}_loss`, d.labels, [
    {{ label: 'loss', data: d.loss, borderColor: '#b91c1c', tension: 0.2, pointRadius: 0 }},
    {{ label: 'loss_ade', data: d.loss_ade, borderColor: '#ea580c', tension: 0.2, pointRadius: 0 }},
  ]);
  makeLineChart(`chart_${{name}}_policy`, d.labels, [
    {{ label: 'reward', data: d.reward, borderColor: '#0f766e', tension: 0.2, pointRadius: 0 }},
    {{ label: 'entropy', data: d.entropy, borderColor: '#0891b2', tension: 0.2, pointRadius: 0 }},
  ]);
}});

if (curriculum && curriculum.labels && curriculum.labels.length) {{
  makeLineChart('chart_curriculum_capacity', curriculum.labels, [
    {{ label: 'G (num_samples)', data: curriculum.g, borderColor: accent, backgroundColor: 'rgba(15,107,92,0.12)', fill: true, tension: 0.2, pointRadius: 4 }},
    {{ label: 'LoRA rank', data: curriculum.rank, borderColor: warm, tension: 0.2, pointRadius: 4 }},
  ], 'phase');
  makeLineChart('chart_curriculum_dials', curriculum.labels, [
    {{ label: 'aux λ', data: curriculum.aux, borderColor: accent, tension: 0.2, pointRadius: 4 }},
    {{ label: 'kl β ×100', data: curriculum.kl.map(v => v == null ? null : v * 100), borderColor: warm, tension: 0.2, pointRadius: 4 }},
    {{ label: 'clip ε', data: curriculum.clip, borderColor: slate, tension: 0.2, pointRadius: 4 }},
  ], 'phase');
}}
if (curriculum && curriculum.fit_labels && curriculum.fit_labels.length) {{
  makeBarChart('chart_fit_ade', curriculum.fit_labels, [
    {{ label: 'mean ADE', data: curriculum.fit_mean, backgroundColor: 'rgba(15,107,92,0.75)' }},
    {{ label: 'median ADE', data: curriculum.fit_med, backgroundColor: 'rgba(196,92,38,0.75)' }},
    {{ label: 'max ADE', data: curriculum.fit_max, backgroundColor: 'rgba(100,116,139,0.55)' }},
  ], 'GT-fit phase');
}}
if (sampleAde.labels && sampleAde.labels.length) {{
  makeBarChart('chart_sample_ade', sampleAde.labels.map(i => 'idx ' + i), [
    {{ label: 'SFT ADE', data: sampleAde.ade_sft, backgroundColor: 'rgba(120,113,108,0.55)' }},
    {{ label: 'GRPO mean ADE', data: sampleAde.ade_grpo, backgroundColor: 'rgba(15,107,92,0.8)' }},
    {{ label: 'min sample ADE', data: sampleAde.min_sample, backgroundColor: 'rgba(109,40,217,0.55)' }},
  ], 'eval sample');
}}

document.querySelectorAll('.phase-disclosure').forEach(details => {{
  details.addEventListener('toggle', () => {{
    if (!details.open) return;
    requestAnimationFrame(() => details.querySelectorAll('canvas').forEach(canvas => {{
      const chart = Chart.getChart(canvas);
      if (chart) chart.resize();
    }}));
  }});
}});

const tocLinks = [...document.querySelectorAll('nav.toc a[href^="#"]')];
const tocSections = tocLinks
  .map(link => document.querySelector(link.getAttribute('href')))
  .filter(Boolean);
if ('IntersectionObserver' in window) {{
  const observer = new IntersectionObserver(entries => {{
    const visible = entries.filter(entry => entry.isIntersecting)
      .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
    if (!visible) return;
    tocLinks.forEach(link => link.classList.toggle(
      'is-active', link.getAttribute('href') === '#' + visible.target.id));
  }}, {{ rootMargin: '-12% 0px -78% 0px' }});
  tocSections.forEach(section => observer.observe(section));
}}
</script>
</body>
</html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-root', default='projects/work_dirs/planner_posttrain/campaign')
    parser.add_argument('--data', default='docs/planner_grpo_lora/report_data.json')
    parser.add_argument('--waypoints', default='docs/planner_grpo_lora/waypoint_viz.json')
    parser.add_argument('--output', default='docs/planner_grpo_lora/index.html')
    parser.add_argument('--skip-analyze', action='store_true')
    args = parser.parse_args()

    campaign_root = args.campaign_root
    if not os.path.isabs(campaign_root):
        campaign_root = os.path.join(REPO_ROOT, campaign_root)
    data_path = args.data if os.path.isabs(args.data) else os.path.join(REPO_ROOT, args.data)
    waypoint_path = args.waypoints if os.path.isabs(args.waypoints) else os.path.join(REPO_ROOT, args.waypoints)
    output = args.output if os.path.isabs(args.output) else os.path.join(REPO_ROOT, args.output)

    if not args.skip_analyze:
        run_analysis(campaign_root, data_path)

    with open(data_path) as handle:
        data = json.load(handle)

    waypoint_data = load_waypoint_data(waypoint_path)
    html_out = render_html(data, waypoint_data)
    html_out = re.sub(r'[ \t]+$', '', html_out, flags=re.MULTILINE)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w') as handle:
        handle.write(html_out)
    print(f'Report: {output}')
    if waypoint_data is None:
        print(f'Note: no waypoint viz at {waypoint_path} — run export_planner_waypoints.py for Section 11.')


if __name__ == '__main__':
    main()
