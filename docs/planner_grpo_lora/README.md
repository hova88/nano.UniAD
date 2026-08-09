# Planner LoRA + GRPO — Experiment Blog

English HTML report for the UniAD planner post-training campaign (LoRA adapters + GRPO on frozen stage-2 checkpoint).

Published version: **https://hova88.github.io/nano.UniAD/**

## View locally

```bash
cd docs/planner_grpo_lora
python -m http.server 8765 --bind 0.0.0.0
```

Open **http://localhost:8765/index.html** (works from Windows host when running in WSL).

The generated page embeds Chart.js, KaTeX, and all required fonts, so charts, equations,
and typography continue to work without an internet connection.

## Regenerate

```bash
python tools/analyze_planner_grpo_campaign.py
python tools/export_planner_waypoints.py
python tools/render_planner_grpo_report.py
```

The analyzer reads the campaign JSONL/manifests, the waypoint exporter reads the selected
checkpoint, and the renderer owns the complete HTML body. Do not hand-edit `index.html`.

## Artifacts

| File | Description |
|------|-------------|
| `index.html` | Full blog (codebase migration, theory, experiments, waypoint plots) |
| `report_data.json` | Aggregated metrics from campaign JSONL logs |
| `waypoint_viz.json` | GT / SFT / GRPO BEV SVGs for selected mini samples |

Campaign logs: `projects/work_dirs/planner_posttrain/campaign/`
