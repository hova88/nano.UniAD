# Plan prompt — UniAD Planner LoRA+GRPO technical blog

Copy everything below the line into a new agent / planning session.

---

## Goal

Produce (or regenerate) a **Thinking Machines–style English long-form technical blog** for UniAD v2.0 planner-only **LoRA + GRPO** post-training on nuScenes mini, served as a single self-contained `docs/planner_grpo_lora/index.html`.

Tone and craft: like https://thinkingmachines.ai/blog/lora/ — meticulous, figure-rich, code-adjacent, cited, not a dashboard dump. Chinese UI copy is forbidden; all prose is English.

---

## Product constraints

1. **Scope honesty:** Open-loop nuScenes **v1.0-mini** metrics only. Never claim official trainval planning SOTA or closed-loop collision rates unless those evals exist.
2. **Two ADE notions must stay distinct:**
   - *Sample-best* minADE/minFDE from training JSONL (`min_g ADE` over G rollouts).
   - *Mean-path* ADE of deterministic μ used at inference (blue curve in waypoint plots).
3. **Default UniAD path stays intact** when GRPO configs are off (`PlanningHeadSingleMode` unchanged).
4. **Artifacts pipeline (regenerate, don’t hand-edit HTML):**
   - `tools/analyze_planner_grpo_campaign.py` → `report_data.json`
   - `tools/export_planner_waypoints.py` → `waypoint_viz.json`
   - `tools/render_planner_grpo_report.py` (+ `blog_theory_sections.py`, `blog_visuals.py`, `blog_render_sections.py`) → `index.html`
5. Serve via `cd docs/planner_grpo_lora && python -m http.server 8765 --bind 0.0.0.0` → `http://localhost:8765/index.html`.

---

## Visual / UX design system

Inspired by Thinking Machines LoRA blog; avoid generic AI purple-on-white.

- **Fonts:** Literata (serif display/body headings), Source Sans 3 (UI/body), IBM Plex Mono (code).
- **Palette:** warm paper `--bg #f7f4ef`, ink `#1a1714`, teal accent `#0f6b5c`, warm copper `#c45c26`, soft rules `#e4ddd3`.
- **Layout:** wide figures (~52rem), narrow text measure (~42rem); square-ish cards (2px radius), light paper shadows.
- **Code figures:** dark panel with `src` path eyebrow + caption under the block.
- **Theory figures:** inline SVG diagrams + live waypoint SVGs from export.
- **Citations:** superscript `[key]` links + end **References** list (LoRA, LoRA Without Regret, GRPO/DeepSeekMath, PPO, UniAD, nuScenes, MMDet3D, HF TRL GRPO).
- **Charts:** Chart.js — global curves, per-phase curves, interactive curriculum (G/rank/aux/kl/clip), fit ADE bars, per-sample ADE bars.

---

## Required document structure

### Front matter
- Brand eyebrow: `UniAD · Planner Post-Training`
- Title + subtitle (migration + experiments + waypoints)
- Hero stats: sample-best minADE, mean-path ADE (12 eval), best minFDE
- Meta: dataset, checkpoint, hardware, total iters, generated UTC

### 1. Motivation
Why planner-only LoRA+GRPO on frozen stage-2; PEFT / low-regret LoRA intuition; explicit mini open-loop scope callout.

### 2. Codebase migration (MMDet3D / UniAD → LoRA+GRPO)
- ASCII/SVG fork diagram: native `forward_train` vs `planner_posttrain_only`
- File inventory table: NEW / MOD / UNCHANGED with roles
- Integration checklist (LoRALinear → PlanningHeadGRPO → Gaussian policy → GRPO → KL → freeze → configs/hooks → tests)
- Design constraints: frozen backbone, LoRA-off = SFT ref, frozen BEV adapter, deploy = cumsum(μ)

### 3. Theory: LoRA (+ code & figure)
- Formula \(W' = W + (\alpha/r)BA\)
- SVG: frozen W + B×A
- Code figure from `projects/mmdet3d_plugin/models/utils/lora.py`
- Mount points: mlp_fuser, decoder FFN/out_proj, reg_branch; no LoRA on bev_adapter
- Cite: Hu et al. LoRA; Thinking Machines “LoRA Without Regret”
- Note lora_B ~ N(0,1e-3) fix (zero-init killed GRPO/KL)

### 4. GRPO deep dive (+ code, figures, citations, live rollouts)
Must explain, with formulas **and** matching code:

| Topic | Must cover |
|-------|------------|
| Bandit mapping | state = frozen BEV/queries/command; action = 6×2 increments; τ=cumsum(Δ); deploy μ |
| Why GRPO | vs L2-only and full PPO (no V(s); group mean baseline) |
| Gaussian policy | Δ ~ N(μ, diag(σ²)); code `_sample_increments` |
| **Rollout** | UniAD once → s → encode plan_query → μ,σ → G noises → R → Â → L; backbone not re-run |
| Live gallery | Real waypoint SVGs (easy / typical / hard, e.g. idx 96 / 8 / 240): GT green, SFT gray, GRPO mean blue, G samples purple + ADE numbers |
| Reward | ADE, FDE, comfort (jerk), collision; \(R = -\sum w\cdot\text{penalty}\); KaTeX-safe (`\tau^{\star}` not `\tau^\*`); code `PlannerReward` |
| Group advantage | \((R-\mathrm{mean})/(\mathrm{std}+\varepsilon)\); SVG bars; code `compute_group_advantages` |
| Clip | PPO-style \(r=\exp(\log\pi-\log\pi_{\mathrm{old}})\); clip SVG; code `grpo_surrogate_loss` |
| Reference KL | LoRA off = SFT; \(\beta(\log\pi_{\mathrm{ref}}-\log\pi_\theta)\); note negative KL caveat |
| Total loss | \(L_{\mathrm{GRPO}}+L_{\mathrm{KL}}+\lambda\,\mathrm{ADE}(\mu)\); grads only LoRA + log_std |

Cite: GRPO/DeepSeekMath, PPO, nuScenes, TRL.

### 5. Implementation sketch
Frozen UniAD → PlanningHeadGRPO train/test paths; `planner_posttrain_only=True`.

### 6. Experiment protocol
Table of all phases 0–6 (samples, epochs, G, rank, goal). Summary metrics table from campaign JSONL. Best mean-path checkpoint callout.

### 6b. Phase design rationale (detailed)
For **each** phase 0…6, same card structure:
- Role / Why this phase exists / Design choices / Key knobs / Success or observed / Lesson
- Curriculum diagram: smoke → warmup → GRPO → full mini → GT-fit → tight (ablation) → GT anchor (resume best=phase4)

Known narrative facts to preserve:
- P0: smoke + strict evidence hook
- P1: high aux, weak RL, 50 frames
- P2: rank16, G=6, balanced rewards
- P3: full mini, G=8, sample-best headline
- P4: optimize mean μ; best mean-path so far (~3.6 m mean, ~0.98 m median; outliers 240/280)
- P5: more aux ablation — did **not** beat P4
- P6: resume P4 best, aux=8, near-imitation marathon

### 6c. Interactive curriculum charts
Chart.js panels:
1. G & LoRA rank vs phase
2. aux λ, KL β×100, clip ε vs phase
3. GT-fit mean/median/max ADE bars
4. Per-sample SFT vs GRPO mean vs min-sample ADE bars

### 7. Code evolution v0–v5
Chronology including LoRA-B init, JSONL hook, curriculum, KL caveat, GT-fit iterations.

### 8–9. Global + per-phase curves
Concatenated training curves; per-phase stats, hyperparams, epoch aggregates.

### 10. SFT vs GRPO comparison
Table contrasting frozen SFT / phase3 sample-best / GT-fit mean-path.

### 10b. GT-fit campaign
Rounds from `fit_campaign.json`; stop targets (mean ADE≤0.5, max≤1.5, mean FDE≤1.0); best so far.

### 11. Waypoint visualization
Full gallery + metrics table + per-step coordinate `<details>` tables.

### 12. Conclusions & roadmap
Defendable mini claims vs not-yet-claimed; next: KL floor, trainval L2@3s, hard-example mining, LoRA-only export.

### 13. Reproduce
Exact commands for campaign, `run_grpo_until_fit.py`, analyze/export/render, HTTP serve.

### References
End list with stable keys: lora, lora-noregret, grpo, ppo, uniad, mmdet3d, nuscenes, trl.

---

## Implementation map (this repo)

| Concern | Path |
|---------|------|
| HTML render entry | `tools/render_planner_grpo_report.py` |
| Theory + interactive HTML | `tools/blog_theory_sections.py` |
| SVG / code-fig / cites | `tools/blog_visuals.py` |
| Phase design + waypoints + fit tables | `tools/blog_render_sections.py` |
| Campaign aggregate | `tools/analyze_planner_grpo_campaign.py` |
| Waypoint export | `tools/export_planner_waypoints.py` |
| Fit loop | `tools/run_grpo_until_fit.py` |
| Core GRPO/LoRA | `planning_head_grpo.py`, `grpo_loss.py`, `lora.py` |
| Configs | `projects/configs/planner_posttrain/phase*.py` |
| Output | `docs/planner_grpo_lora/index.html` |

---

## Acceptance checklist

- [ ] Fully English; KaTeX formulas render (no `\tau^\*` / broken Comfort lines)
- [ ] Every major GRPO idea has **formula + code figure + diagram or live viz** where applicable
- [ ] Inline citations + References section
- [ ] Live rollout gallery inside §4.3 and full gallery in §11
- [ ] Interactive curriculum charts populate from `report_data` / `fit_campaign` / `waypoint_viz`
- [ ] Phase design cards for all phases including GT-fit
- [ ] Scope callouts: mini open-loop; sample-best ≠ mean-path
- [ ] Regenerable via analyze → export → render; no hand-maintained HTML body
- [ ] Visual identity matches the warm paper / Literata / teal system above

---

## Optional next upgrades (if asked)

1. Full factorial rank × G sweep JSONL + TM-style multi-line loss plots
2. Hard-frame oversampling for idx 240/280; update gallery after new checkpoint
3. Official nuScenes val L2@3s / collision tables when trainval runs exist
4. Interactive Plotly 3D trajectories (only if requested)
