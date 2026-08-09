"""Static English content and HTML section builders for the planner GRPO blog."""

from __future__ import annotations

import html
import os


def esc(x):
    return html.escape(str(x)) if x is not None else '—'


CODEBASE_FILES = [
    ('NEW', 'projects/mmdet3d_plugin/models/utils/lora.py',
     'LoRALinear wrapper; apply_lora_to_planning_head(); set_planning_head_lora_enabled().'),
    ('NEW', 'projects/mmdet3d_plugin/uniad/dense_heads/planning_head_grpo.py',
     'PlanningHeadGRPO: Gaussian waypoint policy, G-sample GRPO train, deterministic mean inference.'),
    ('NEW', 'projects/mmdet3d_plugin/losses/grpo_loss.py',
     'PlannerReward, group advantages, clipped surrogate, reference KL helpers.'),
    ('NEW', 'projects/mmdet3d_plugin/uniad/hooks/grpo_experiment.py',
     'Per-iteration JSONL logging (PlannerGRPOExperimentHook).'),
    ('NEW', 'projects/mmdet3d_plugin/uniad/hooks/grpo_evidence.py',
     'Smoke invariants: frozen base params, LoRA-only grads.'),
    ('NEW', 'projects/configs/planner_posttrain/*.py',
     'Phased experiment configs (_base_grpo, phase0–phase3).'),
    ('NEW', 'tests/test_planner_grpo_lora.py',
     'Unit tests: LoRA disable, shapes, frozen base, group advantages.'),
    ('NEW', 'tools/run_planner_grpo_experiments.py', 'Multi-phase campaign orchestrator.'),
    ('NEW', 'tools/analyze_planner_grpo_campaign.py', 'Aggregate JSONL → report_data.json.'),
    ('NEW', 'tools/export_planner_waypoints.py', 'GT / SFT / GRPO waypoint BEV SVG export.'),
    ('NEW', 'tools/render_planner_grpo_report.py', 'This blog generator.'),
    ('MOD', 'projects/mmdet3d_plugin/uniad/detectors/uniad_e2e.py',
     'planner_posttrain_only flag; no_grad backbone; planning-only losses.'),
    ('MOD', 'projects/mmdet3d_plugin/datasets/nuscenes_e2e_dataset.py',
     'max_train_samples for phased subsampling.'),
    ('MOD', 'projects/mmdet3d_plugin/uniad/dense_heads/__init__.py', 'Register PlanningHeadGRPO.'),
    ('MOD', 'projects/mmdet3d_plugin/losses/__init__.py', 'Register PlannerReward.'),
    ('MOD', 'projects/mmdet3d_plugin/uniad/hooks/__init__.py', 'Register new hooks.'),
    ('UNCHANGED', 'projects/mmdet3d_plugin/uniad/dense_heads/planning_head.py',
     'PlanningHeadSingleMode — default when GRPO config not used.'),
    ('UNCHANGED', 'projects/configs/stage2_e2e/base_e2e.py',
     'Original stage-2 training path untouched.'),
]

INTEGRATION_STEPS = [
    ('1', 'Add LoRALinear',
     'Wrap selected nn.Linear modules in the planning head. Freeze base weights; train only A and B matrices.'),
    ('2', 'Subclass planning head',
     'PlanningHeadGRPO extends PlanningHeadSingleMode. Reuse mlp_fuser → TransformerDecoder → reg_branch path.'),
    ('3', 'Gaussian waypoint policy',
     'reg_branch output (pre-cumsum) = mean μ of 6×2 increments. Learn log_std[T,2]. Trajectory = cumsum(Δ).'),
    ('4', 'GRPO training forward',
     'Sample G trajectories without re-running frozen backbone. Compute group-relative advantages and clipped surrogate.'),
    ('5', 'Reference policy KL',
     'Disable LoRA adapters; compute ref log-prob on same samples. Anchor to stage-2 SFT planner.'),
    ('6', 'planner_posttrain_only on UniAD',
     'Freeze all parameters; re-enable LoRA + log_std. Run track/motion under torch.no_grad(); optimize planning only.'),
    ('7', 'Configs + hooks',
     'Register head/loss/hooks in mmcv. Add phased configs and JSONL experiment logging.'),
    ('8', 'Validation',
     'pytest unit tests + mini campaign + waypoint export for qualitative BEV plots.'),
]

CODEBASE_DIAGRAM = '''
<figure class="viz-fig architecture-fork">
<svg viewBox="0 0 820 410" xmlns="http://www.w3.org/2000/svg" class="viz-svg concept-svg"
 role="img" aria-label="Native UniAD training path and opt-in planner post-training fork">
 <defs><marker id="fork-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#746c65"/></marker></defs>
 <rect width="820" height="410" fill="#fbf8f3"/>
 <text x="42" y="31" class="sv-kicker">ONE ENTRY POINT · TWO EXPLICIT PATHS</text>
 <text x="42" y="53" class="sv-title">The migration is a guarded fork, not a rewrite</text>
 <rect x="302" y="79" width="216" height="52" rx="2" fill="#1a1714"/>
 <text x="410" y="101" text-anchor="middle" class="sv-kicker" fill="#bdb4aa">SHARED ENTRY</text>
 <text x="410" y="120" text-anchor="middle" font-family="IBM Plex Mono" font-size="12" fill="#fffaf2">UniAD.forward_train()</text>
 <path d="M410 131 V159 M410 159 C288 159 220 180 220 203 M410 159 C532 159 600 180 600 203" fill="none" stroke="#746c65" marker-end="url(#fork-arrow)"/>
 <text x="198" y="190" text-anchor="end" class="sv-kicker" fill="#746c65">DEFAULT</text>
 <text x="622" y="190" class="sv-kicker" fill="#c45c26">OPT-IN GUARD</text>
 <rect x="52" y="205" width="336" height="142" rx="2" fill="#fffdf9" stroke="#d7cfc5"/>
 <text x="76" y="232" class="sv-kicker">NATIVE STAGE-2</text>
 <text x="76" y="258" class="sv-math">track · map · motion · occupancy</text>
 <path d="M76 276 H364" stroke="#e4ddd3"/>
 <text x="76" y="302" class="sv-mono">PlanningHeadSingleMode</text>
 <text x="76" y="326" class="sv-note">L2 planning loss · unchanged configs</text>
 <rect x="432" y="205" width="336" height="142" rx="2" fill="#eaf4f1" stroke="#0f6b5c"/>
 <text x="456" y="232" class="sv-kicker" fill="#0f6b5c">planner_posttrain_only = True</text>
 <text x="456" y="258" class="sv-math">frozen state · no_grad</text>
 <path d="M456 276 H744" stroke="#cfe2dd"/>
 <text x="456" y="302" class="sv-mono">PlanningHeadGRPO + LoRA</text>
 <text x="456" y="326" class="sv-note">G futures → reward → loss → deterministic μ</text>
 <g transform="translate(55 376)"><rect width="12" height="12" fill="#fffdf9" stroke="#d7cfc5"/><text x="20" y="11" class="sv-note">default path remains byte-for-byte available</text>
 <rect x="380" width="12" height="12" fill="#eaf4f1" stroke="#0f6b5c"/><text x="400" y="11" class="sv-note">post-training activates only by configuration</text></g>
</svg>
<figcaption>The only architectural branch is the configuration guard. Turning GRPO off leaves
<code>PlanningHeadSingleMode</code> and the native stage-2 path intact.</figcaption>
</figure>
'''

# Detailed design rationale for each campaign phase (English blog content).
PHASE_DESIGNS = [
    {
        'id': 'phase0_smoke',
        'title': 'Phase 0 — Smoke (pipeline verification)',
        'role': 'Sanity gate before any real optimization',
        'why': (
            'Before spending GPU hours on curriculum training, we need a one-iteration '
            'proof that the LoRA+GRPO stack is wired correctly: frozen backbone, LoRA-only '
            'gradients, reward tensors, JSONL logging, and evidence hooks. A single fixed '
            'frame (smoke_index=8) makes failures cheap and deterministic.'
        ),
        'design': [
            '1 sample × 1 epoch × G=4 — minimal compute; fails in minutes, not hours.',
            'strict PlannerGRPOEvidenceHook — asserts base weights frozen, LoRA grads non-zero.',
            'Default-ish GRPO knobs (clip=0.2, kl=0.01, aux=1.0, rank=8) — exercise the full loss, not a stripped stub.',
            'Cold start from uniad_base_e2e.pth — also catches LoRA key remapping / checkpoint load bugs.',
        ],
        'knobs': 'G=4 · rank=8 · aux=1.0 · kl_coef=0.01 · clip=0.2 · lr=1e-4 (base)',
        'success': (
            'Train completes with returncode 0; evidence JSON shows LoRA grads live; '
            'JSONL has one row with finite loss / reward / minADE. Metric quality is irrelevant here.'
        ),
        'lesson': (
            'Zero-init LoRA-B made GRPO/KL identically zero at step 0 — discovered and fixed before later phases.'
        ),
    },
    {
        'id': 'phase1_warmup',
        'title': 'Phase 1 — Warmup (stabilize LoRA via imitation)',
        'role': 'Move the adapter into a useful basin without aggressive RL',
        'why': (
            'Fresh LoRA adapters start near the SFT planner. Jumping straight into high-G GRPO '
            'with strong reward weights produces noisy advantages and can push μ far from GT. '
            'We first warm LoRA with a high auxiliary ADE loss (supervised mean-path imitation) '
            'on a small 50-frame subset, with weak RL signal and tiny KL.'
        ),
        'design': [
            '50 samples × 2 epochs — enough diversity to move LoRA, small enough to iterate quickly.',
            'aux_loss_weight=2.0 — mean trajectory μ is pulled toward GT via PlanningLoss.',
            'reward weights halved (ADE/FDE 0.5) — GRPO is present but not dominant.',
            'kl_coef=0.001 — allow the policy to leave the SFT reference gently.',
            'lr=5e-5, rank=8 — conservative capacity; avoid overfitting the 50-frame pocket.',
            'G=4 — cheap exploration while the mean path learns.',
        ],
        'knobs': 'G=4 · rank=8 · aux=2.0 · kl_coef=0.001 · clip=0.2 · lr=5e-5 · 50 samples × 2 ep',
        'success': (
            'Sample-best minADE drops below ~1 m on the warmup set; loss_ade becomes the '
            'primary driver; KL stays small and non-pathological.'
        ),
        'lesson': (
            'Warmup is the hinge of the curriculum: without it, phase2/3 need many more '
            'iters to recover a usable mean path.'
        ),
    },
    {
        'id': 'phase2_grpo',
        'title': 'Phase 2 — GRPO (balanced policy optimization)',
        'role': 'Turn on real group-relative RL with more capacity',
        'why': (
            'Once LoRA can imitate, we introduce a balanced GRPO recipe: more samples G, '
            'higher LoRA rank, and reward weights that care about FDE and collision — '
            'not only ADE. Data grows to 100 frames so advantages are estimated on a richer '
            'set of scenes, still short of the full mini.'
        ),
        'design': [
            'Resume from phase1 checkpoint — continue adapters, do not reset exploration.',
            'rank 8→16, α 16→32 — extra capacity for multi-scene waypoint corrections.',
            'G=6 — better group statistics for relative advantages without full-campaign cost.',
            'aux=0.5 — imitation still anchors μ; GRPO can improve sample-best without ignoring the mean.',
            'reward ADE:FDE:collision:comfort = 1.0 : 1.5 : 2.5 : 0.1 — endpoint & safety weighted up.',
            'clip_eps=0.15 — slightly tighter PPO-style clipping as policy updates grow.',
            '100 samples × 3 epochs — mid-scale curriculum step before full mini.',
        ],
        'knobs': 'G=6 · rank=16 · aux=0.5 · kl_coef=0.01 · clip=0.15 · lr=1e-4 · 100 samples × 3 ep',
        'success': (
            'Training log sample-best minADE/minFDE keep improving vs phase1; '
            'reward_mean rises; no NaN / dead LoRA grads.'
        ),
        'lesson': (
            'Collision reward stayed ~0 on mini — sparse positives; keep the term for API '
            'compatibility but do not claim safety gains yet.'
        ),
    },
    {
        'id': 'phase3_sota',
        'title': 'Phase 3 — Full mini (maximum exploration budget)',
        'role': 'Scale the balanced recipe to all 323 mini frames',
        'why': (
            'This is the campaign’s strongest full-mini checkpoint under open-loop sample-best metrics. '
            'We use the full nuScenes mini train split, G=8 for richer groups, and a slightly '
            'higher KL to keep the policy from drifting too far from SFT while grouped sampling '
            'tests whether any rollout reaches a better future.'
        ),
        'design': [
            'Resume from phase2 — curriculum continuity across data scale jumps.',
            '323 samples × 3 epochs (~969 iters) — full mini coverage.',
            'G=8 — largest group size in the campaign (VRAM ~7.3 GiB on 4060 Ti).',
            'aux=0.3 — lean more on GRPO sample-best; mean path still supervised lightly.',
            'kl_coef=0.015 — stronger SFT anchor at scale.',
            'reward FDE=2.0, collision=3.0 — emphasize endpoint accuracy for planning eval style.',
            'lr=8e-5 — slight decay vs phase2 for stability on more data.',
        ],
        'knobs': 'G=8 · rank=16 · aux=0.3 · kl_coef=0.015 · clip=0.12 · lr=8e-5 · 323 × 3 ep',
        'success': (
            'Sample-best minFDE reaches ~0.05 m in logs; best minADE hits 0 on easy frames. '
            'This is the headline phase-3 mini result — not yet mean-path GT fit.'
        ),
        'lesson': (
            'Sample-best ≠ deployable mean. Waypoint export showed mean-path ADE still ~4 m '
            'with outliers 240/280. The later ratio audit also showed clip_fraction=0 throughout, '
            'so no causal gain should be assigned to clipping.'
        ),
    },
    {
        'id': 'phase4_fit_gt',
        'title': 'Phase 4 — GT fit (optimize the inference mean path)',
        'role': 'Close the train/deploy gap: make μ hug GT',
        'why': (
            'Inference uses the deterministic mean μ (cumsum), not the best of G samples. '
            'Phase3 was selected by sample-best logs, so purple rollouts can look great while '
            'the blue mean path lags. Phase4 flips the objective mix toward aux ADE and '
            'tighter σ so the deployed trajectory is the thing we improve.'
        ),
        'design': [
            'Resume phase3 epoch_3 — keep the best sample-search adapters as a warm start.',
            'aux_loss_weight=2.5 — strong PlanningLoss on μ (imitation dominates again).',
            'reward ADE/FDE = 2.0 / 3.0 — even the GRPO branch prefers endpoint-accurate samples.',
            'max_log_std=-1.0 (was up to +2) — shrink exploration; force samples near μ.',
            'kl_coef=0.005 — freer adaptation of LoRA away from SFT when GT pull is strong.',
            'G=6, 5 epochs, lr=5e-5 — longer fine-tune at moderate exploration cost.',
            'Collision/comfort downweighted — GT ADE is the primary product metric this phase.',
        ],
        'knobs': 'G=6 · aux=2.5 · kl=0.005 · clip=0.10 · lr=5e-5 · log_std∈[-6,-1] · 323 × 5 ep',
        'success': (
            'Best mean-path eval so far: mean ADE 3.60 m, median 0.98 m on 12 frames. '
            'Most scenes look good; hard outliers remain.'
        ),
        'lesson': (
            'Median ≈ 1 m is encouraging; max ADE ≈ 19 m (idx 240/280) proves we need '
            'either hard-example mining or even stronger mean supervision.'
        ),
    },
    {
        'id': 'phase5_tight_fit',
        'title': 'Phase 5 — Tight fit (more imitation, less entropy)',
        'role': 'Stress-test whether “more aux + less KL” beats phase4',
        'why': (
            'Hypothesis: if phase4’s bottleneck is residual exploration / weak imitation, '
            'raising aux to 4.0 and clamping σ further should improve mean-path ADE. '
            'This phase is an ablation-style continuation, not a guaranteed upgrade.'
        ),
        'design': [
            'Resume phase4 latest — continue the GT-fit direction.',
            'aux=4.0, ADE/FDE rewards 3/4 — near-imitation with GRPO as a secondary nudge.',
            'kl_coef=0.002, clip=0.08 — very conservative policy updates.',
            'max_log_std=-2.0 — almost deterministic sampling.',
            'lr=3e-5 — smaller steps to avoid overshooting the phase4 basin.',
            'Same 323×5 schedule for a fair comparison to phase4.',
        ],
        'knobs': 'G=6 · aux=4.0 · kl=0.002 · clip=0.08 · lr=3e-5 · log_std∈[-7,-2] · 323 × 5 ep',
        'success': (
            'Did not beat phase4 on mean-path ADE (3.65 m vs 3.60 m). Confirms that '
            'simply cranking aux is not enough when a few hard frames dominate the mean.'
        ),
        'lesson': (
            'Keep phase4 as the best mean-path checkpoint. Next steps should target '
            'outliers (oversampling / hard mining) rather than globally higher aux alone.'
        ),
    },
    {
        'id': 'phase6_gt_anchor',
        'title': 'Phase 6 — GT anchor (near-imitation marathon)',
        'role': 'Long, low-LR push of μ toward GT from the best phase4 weights',
        'why': (
            'Phase5 overshot the phase4 basin. Phase6 therefore resumes phase4 epoch_5 '
            '(not phase5), sets aux=8.0 (almost pure imitation), nearly zeros KL, and '
            'runs 8 epochs at lr=2e-5 so μ can slowly absorb remaining easy/medium errors '
            'while GRPO remains a light regularizer via G=4.'
        ),
        'design': [
            'Explicit load_from=phase4_fit_gt/epoch_5.pth — discard phase5 regression.',
            'aux=8.0 — PlanningLoss on μ is the primary objective.',
            'kl_coef=0.0005, clip=0.05, G=4 — minimal RL / exploration overhead.',
            'max_log_std=-3.0 — samples stay tightly around the mean path.',
            'reward ADE/FDE = 5/6 — if GRPO fires, it still prefers GT-aligned samples.',
            '8 epochs — longer horizon for slow LoRA updates on full mini.',
            'Stop criterion via run_grpo_until_fit.py: mean ADE≤0.5, max ADE≤1.5, mean FDE≤1.0 on 12 eval frames.',
        ],
        'knobs': 'G=4 · aux=8.0 · kl=0.0005 · clip=0.05 · lr=2e-5 · log_std∈[-8,-3] · 323 × 8 ep',
        'success': (
            'In progress / pending eval. Target is mean-path ADE that visually overlays GT '
            'on the eval set, including former outliers if possible.'
        ),
        'lesson': (
            'Curriculum principle: when a later phase regresses, branch from the best prior '
            'checkpoint — never blindly resume the latest failed experiment.'
        ),
    },
]


def render_phase_design_section() -> str:
    """Render the detailed per-phase design-rationale section for the blog."""
    cards = ''
    handoffs = (
        'With the gradient path proven, the next question is whether LoRA can recover a useful mean.',
        'With a stable mean, the next question is whether grouped futures add useful preference information.',
        'With balanced sampling working, the next question is whether the recipe survives full-mini scale.',
        'With a strong sampled future found, the next question becomes the article’s central one: where is μ?',
        'With μ improved, the next question is whether simply increasing imitation closes the outlier tail.',
        'When that ablation regresses, the evidence says to resume the best branch instead of the latest one.',
        'The remaining question moves outside this campaign: strict behavior-policy replay and hard-frame mining.',
    )
    for i, d in enumerate(PHASE_DESIGNS, start=1):
        bullets = ''.join(f'<li>{esc(x)}</li>' for x in d['design'])
        cards += f'''
        <article id="design-{esc(d['id'])}" class="evo-card phase-design">
          <h3>{i}. {esc(d['title'])}</h3>
          <p class="lede"><strong>Role:</strong> {esc(d['role'])}</p>
          <p><strong>Why this phase exists.</strong> {esc(d['why'])}</p>
          <p><strong>Design choices.</strong></p>
          <ul>{bullets}</ul>
          <p><strong>Key knobs:</strong> <code>{esc(d['knobs'])}</code></p>
          <p class="insight"><strong>Success criterion / observed:</strong> {esc(d['success'])}</p>
          <p class="issue"><strong>Lesson:</strong> {esc(d['lesson'])}</p>
          <p class="phase-handoff"><span>Next question</span>{esc(handoffs[i - 1])}</p>
        </article>'''

    return f'''<section id="phase-design">
  <h2>6b. Why the question changes phase by phase</h2>
  <p>The campaign is a deliberate curriculum, not a single long GRPO run. Early phases buy
  correctness and a usable LoRA basin; middle phases unlock group-relative RL at scale; late
  phases close the gap between <em>sample-best</em> training metrics and the
  <em>deterministic mean path</em> used at inference.</p>
  <figure class="viz-fig curriculum-map">
  <svg viewBox="0 0 820 350" xmlns="http://www.w3.org/2000/svg" class="viz-svg concept-svg"
   role="img" aria-label="Seven-phase curriculum following the gap between sampled and deployed paths">
    <defs><marker id="curr-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#746c65"/></marker></defs>
    <rect width="820" height="350" fill="#fbf8f3"/>
    <text x="42" y="30" class="sv-kicker">THE CURRICULUM CHANGES ITS QUESTION, NOT ITS THEME</text>
    <text x="42" y="52" class="sv-title">From “does it run?” to “does the deployed mean follow GT?”</text>
    <path d="M98 121 H714" stroke="#d7cfc5" stroke-width="2"/>
    <g font-family="Source Sans 3">
      <g transform="translate(98 121)"><circle r="25" fill="#1a1714"/><text y="5" text-anchor="middle" font-size="12" fill="white">P0</text><text y="46" text-anchor="middle" class="sv-label">prove</text><text y="63" text-anchor="middle" class="sv-note">wiring</text></g>
      <g transform="translate(201 121)"><circle r="25" fill="#d7e9e4" stroke="#0f6b5c"/><text y="5" text-anchor="middle" font-size="12" fill="#0f6b5c">P1</text><text y="46" text-anchor="middle" class="sv-label">stabilize</text><text y="63" text-anchor="middle" class="sv-note">μ</text></g>
      <g transform="translate(304 121)"><circle r="25" fill="#e9e0f7" stroke="#7c3aed"/><text y="5" text-anchor="middle" font-size="12" fill="#7c3aed">P2</text><text y="46" text-anchor="middle" class="sv-label">compare</text><text y="63" text-anchor="middle" class="sv-note">G=6</text></g>
      <g transform="translate(407 121)"><circle r="31" fill="#7c3aed"/><text y="5" text-anchor="middle" font-size="12" fill="white">P3</text><text y="52" text-anchor="middle" class="sv-label">sample-best</text><text y="69" text-anchor="middle" class="sv-note">full mini</text></g>
      <g transform="translate(510 121)"><circle r="31" fill="#2563eb"/><text y="5" text-anchor="middle" font-size="12" fill="white">P4</text><text y="52" text-anchor="middle" class="sv-label">mean path</text><text y="69" text-anchor="middle" class="sv-note">best μ</text></g>
      <g transform="translate(613 121)"><circle r="25" fill="#f4d8c9" stroke="#c45c26"/><text y="5" text-anchor="middle" font-size="12" fill="#9a431d">P5</text><text y="46" text-anchor="middle" class="sv-label">ablate</text><text y="63" text-anchor="middle" class="sv-note">regresses</text></g>
      <g transform="translate(716 121)"><circle r="25" fill="#d7e9e4" stroke="#0f6b5c"/><text y="5" text-anchor="middle" font-size="12" fill="#0f6b5c">P6</text><text y="46" text-anchor="middle" class="sv-label">anchor</text><text y="63" text-anchor="middle" class="sv-note">pending</text></g>
    </g>
    <path d="M613 207 C613 270 510 270 510 207" fill="none" stroke="#c45c26" stroke-width="2" marker-end="url(#curr-arrow)"/>
    <text x="561" y="292" text-anchor="middle" class="sv-label" fill="#c45c26">resume the best checkpoint, not the latest</text>
    <g transform="translate(48 318)"><line x2="136" stroke="#7c3aed" stroke-width="3"/><text x="145" y="4" class="sv-note">purple: find one good sampled future</text>
    <line x1="390" x2="526" stroke="#2563eb" stroke-width="3"/><text x="535" y="4" class="sv-note">blue: improve the deployed mean</text></g>
  </svg>
  <figcaption>Every phase resolves one uncertainty and hands a narrower question to the next.
  Phase 5 is a branch that failed; phase 6 deliberately returns to the phase-4 basin.</figcaption>
  </figure>
  {cards}
</section>'''



def render_codebase_table() -> str:
    rows = ''
    tag_style = {'NEW': 'tag-new', 'MOD': 'tag-mod', 'UNCHANGED': 'tag-unchanged'}
    for kind, path, desc in CODEBASE_FILES:
        rows += f'''<tr>
          <td><span class="tag {tag_style[kind]}">{kind}</span></td>
          <td><code>{esc(path)}</code></td>
          <td>{esc(desc)}</td>
        </tr>'''
    return f'''<table class="kv codebase">
      <thead><tr><th>Status</th><th>Path</th><th>Role</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>'''


def render_integration_steps() -> str:
    rows = ''
    for num, title, body in INTEGRATION_STEPS:
        rows += f'''<li><strong>Step {num} — {esc(title)}.</strong> {esc(body)}</li>'''
    return f'<ol class="steps">{rows}</ol>'


def render_waypoint_section(waypoint_data: dict | None) -> str:
    if not waypoint_data or not waypoint_data.get('samples'):
        return '''<section id="waypoints">
  <h2>11. Put the blue deployment path under a microscope</h2>
  <p class="lede">Waypoint export not found. Run:
  <code>python tools/export_planner_waypoints.py</code> then regenerate this report.</p>
</section>'''

    samples = waypoint_data['samples']
    grid = ''
    metric_rows = ''
    detail_blocks = ''

    for rec in samples:
        m = rec['metrics']
        idx = rec['sample_index']
        grid += f'''<figure class="wp-figure">
          {rec['svg']}
          <figcaption>Sample index {idx} · ADE SFT {m['ade_sft']:.3f} m → GRPO mean {m['ade_grpo_mean']:.3f} m
            · exported G-rollout minADE {m['min_sample_ade']:.3f} m</figcaption>
        </figure>'''
        metric_rows += f'''<tr>
          <td>{idx}</td>
          <td>{m['ade_sft']:.3f}</td>
          <td>{m['ade_grpo_mean']:.3f}</td>
          <td>{m['fde_sft']:.3f}</td>
          <td>{m['fde_grpo_mean']:.3f}</td>
          <td>{m['min_sample_ade']:.3f}</td>
          <td>{m['mean_sample_ade']:.3f}</td>
        </tr>'''

        gt = rec['gt_waypoints']
        sft = rec['sft_waypoints']
        grpo = rec['grpo_mean_waypoints']
        wp_rows = ''
        for t in range(len(gt)):
            wp_rows += f'''<tr>
              <td>{t + 1}</td>
              <td>({gt[t][0]:.2f}, {gt[t][1]:.2f})</td>
              <td>({sft[t][0]:.2f}, {sft[t][1]:.2f})</td>
              <td>({grpo[t][0]:.2f}, {grpo[t][1]:.2f})</td>
              <td>{((grpo[t][0]-gt[t][0])**2 + (grpo[t][1]-gt[t][1])**2)**0.5:.3f}</td>
            </tr>'''
        detail_blocks += f'''<details>
          <summary>Per-step coordinates — sample {idx}</summary>
          <table class="kv wp-table">
            <thead><tr><th>Step</th><th>GT (x, y)</th><th>SFT</th><th>GRPO mean</th><th>|GRPO−GT|</th></tr></thead>
            <tbody>{wp_rows}</tbody>
          </table>
        </details>'''

    return f'''<section id="waypoints">
  <h2>11. Put the blue deployment path under a microscope</h2>
  <p>Each panel shows <strong>6 future waypoints</strong> in the ego LiDAR frame
  (<em>x</em> forward, <em>y</em> left). The black dot is the ego origin.
  We compare three planners on identical frozen backbone features:</p>
  <ul>
    <li><strong>Green solid</strong> — ground-truth expert trajectory from nuScenes.</li>
    <li><strong>Gray dashed</strong> — frozen stage-2 SFT planner (<code>uniad_base_e2e.pth</code>, LoRA off).</li>
    <li><strong>Blue solid</strong> — GRPO post-trained planner (deterministic mean μ, no sampling).</li>
    <li><strong>Purple dashed</strong> — {len(samples[0].get('grpo_sample_waypoints', []))} stochastic GRPO rollouts
      (same μ, learned σ; used only during training for group advantages).</li>
  </ul>
  <p class="callout"><strong>Reading the plots:</strong> The campaign headline
  <em>sample-best</em> metric comes from training JSONL. The purple minimum shown here is a separate,
  seeded export-time diagnostic over G rollouts. At inference we deploy the blue mean path only.</p>
  <div class="wp-grid">{grid}</div>
  <h3>Quantitative comparison (open-loop, 6 steps)</h3>
  <table class="kv">
    <thead><tr>
      <th>Sample</th><th>ADE SFT</th><th>ADE GRPO mean</th>
      <th>FDE SFT</th><th>FDE GRPO mean</th><th>export G minADE</th><th>export G mean ADE</th>
    </tr></thead>
    <tbody>{metric_rows}</tbody>
  </table>
  <h3>Per-step waypoint tables</h3>
  {detail_blocks}
</section>'''


def render_fit_campaign_section(
    fit_campaign: dict | None,
    conclusions: dict,
    phases: list[dict] | None = None,
) -> str:
    if not fit_campaign or not fit_campaign.get('rounds'):
        return ''

    rows = ''
    seen = set()
    for rnd in fit_campaign['rounds']:
        seen.add(rnd.get('phase'))
        m = rnd.get('metrics', {})
        if m.get('status') != 'ok':
            rows += f'''<tr>
              <td>{esc(rnd.get('phase'))}</td>
              <td colspan="6"><em>training/eval incomplete</em></td>
            </tr>'''
            continue
        t = rnd.get('target', {})
        hit = (
            m['mean_ade'] <= t.get('mean_ade', 999)
            and m['max_ade'] <= t.get('max_ade', 999)
            and m['mean_fde'] <= t.get('mean_fde', 999)
        )
        rows += f'''<tr>
          <td>{esc(rnd.get('phase'))}</td>
          <td>{m['mean_ade']:.3f} m</td>
          <td>{m.get('median_ade', 0):.3f} m</td>
          <td>{m['max_ade']:.3f} m</td>
          <td>{m['mean_fde']:.3f} m</td>
          <td>{'✓' if hit else '—'}</td>
          <td><code>{esc(os.path.basename(rnd.get('checkpoint', '')))}</code></td>
        </tr>'''

    for phase in phases or []:
        if phase['name'] not in {'phase4_fit_gt', 'phase5_tight_fit', 'phase6_gt_anchor'}:
            continue
        if phase['name'] in seen:
            continue
        rows += f'''<tr>
          <td>{esc(phase['name'])}</td>
          <td colspan="6"><em>mean-path evaluation pending; training status: {esc(phase.get('status'))}</em></td>
        </tr>'''

    target = fit_campaign['rounds'][0].get('target', {})
    best_ckpt = conclusions.get('best_checkpoint', '—')
    best_phase = conclusions.get('best_fit_phase', '—')

    return f'''<section id="gt-fit">
  <h2>10b. Chase the metric that deployment actually uses</h2>
  <p>After phase3, we run additional GRPO phases optimizing the <strong>deterministic mean trajectory</strong>
  (inference path), not just sample-best minADE over G rollouts. Evaluation uses 12 held-out frame indices
  on nuScenes mini.</p>
  <table class="kv">
    <thead><tr>
      <th>Phase</th><th>Mean ADE</th><th>Median ADE</th><th>Max ADE</th>
      <th>Mean FDE</th><th>Target met?</th><th>Checkpoint</th>
    </tr></thead>
    <tbody>{rows}</tbody>
  </table>
  <p class="callout">
    <strong>Stop target:</strong> mean ADE ≤ {target.get('mean_ade', 0.5)} m,
    max ADE ≤ {target.get('max_ade', 1.5)} m,
    mean FDE ≤ {target.get('mean_fde', 1.0)} m.<br/>
    <strong>Best so far:</strong> {esc(best_phase)} —
    <code>{esc(best_ckpt)}</code><br/>
    <strong>Key finding:</strong> median ADE ≈ 1 m on most frames, but hard scenes (idx 240, 280) remain outliers.
  </p>
</section>'''

def render_grpo_deep_dive_section(waypoint_data=None, policy_audit=None) -> str:
    """Delegate to blog_theory_sections (figures + code + citations)."""
    from tools.blog_theory_sections import render_grpo_deep_dive_section as _impl
    return _impl(waypoint_data, policy_audit)


def render_lora_theory_section() -> str:
    from tools.blog_theory_sections import render_lora_theory_section as _impl
    return _impl()


def render_interactive_curriculum_section(data: dict) -> str:
    from tools.blog_theory_sections import render_interactive_curriculum_section as _impl
    return _impl(data)
