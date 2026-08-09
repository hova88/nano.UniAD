"""Theory sections with interleaved figures, code, and citations."""

from __future__ import annotations

import json

from tools.blog_visuals import (
    cite,
    code_figure,
    esc,
    figure_svg,
    narrative_spine,
    render_references,
    source_block,
    svg_clip_ratio,
    svg_group_advantage,
    svg_lora_update,
    svg_mdp_waypoints,
    svg_policy_tensor_anatomy,
    svg_reference_kl,
    svg_reward_geometry,
    svg_rollout_pipeline,
    svg_total_loss_gradient,
)

# Short aliases for inline citations
C_LORA = cite('lora', 'Hu et al. LoRA', 'https://arxiv.org/abs/2106.09685')
C_TM = cite('lora-noregret', 'Thinking Machines LoRA Without Regret',
            'https://thinkingmachines.ai/blog/lora/')
C_GRPO = cite('grpo', 'DeepSeekMath / GRPO', 'https://arxiv.org/abs/2402.03300')
C_PPO = cite('ppo', 'Schulman et al. PPO', 'https://arxiv.org/abs/1707.06347')
C_UNIAD = cite('uniad', 'UniAD', 'https://arxiv.org/abs/2212.10156')
C_NUSC = cite('nuscenes', 'nuScenes', 'https://arxiv.org/abs/1903.11027')
C_TRL = cite('trl', 'HF TRL GRPO', 'https://huggingface.co/docs/trl/main/en/grpo_trainer')


LORA_PATH = 'projects/mmdet3d_plugin/models/utils/lora.py'
HEAD_PATH = 'projects/mmdet3d_plugin/uniad/dense_heads/planning_head_grpo.py'
LOSS_PATH = 'projects/mmdet3d_plugin/losses/grpo_loss.py'

CODE_LORA_FWD = source_block(LORA_PATH, 'LoRALinear.forward')
CODE_SAMPLE = source_block(HEAD_PATH, 'PlanningHeadGRPO._sample_increments')
CODE_TRAIN = source_block(HEAD_PATH, 'PlanningHeadGRPO.forward_train')
CODE_REWARD = source_block(LOSS_PATH, 'PlannerReward.forward')
CODE_ADV = source_block(LOSS_PATH, 'compute_group_advantages')
CODE_CLIP = source_block(LOSS_PATH, 'grpo_surrogate_loss')
CODE_KL = source_block(LOSS_PATH, 'reference_kl_loss')


def render_lora_theory_section() -> str:
    return f'''
<section id="theory-lora">
  {narrative_spine(2, 'Keep the representation fixed; learn only the smallest useful correction.')}
  <h2>3. Adapt the map, not the world: LoRA on the planner</h2>
  <p>Post-training a full UniAD stack is expensive and risks catastrophic forgetting of
  perception. Following the PEFT intuition in {C_LORA} and the “low-regret LoRA” regime
  emphasized by {C_TM}, we freeze stage-2 weights and train only low-rank adapters on the
  planning head — plus a tiny <code>log_std</code> for the Gaussian policy.</p>

  {figure_svg(svg_lora_update(),
    'LoRA replaces each selected Linear with W′ = W + (α/r)BA. Only A and B train; '
    'disabling the adapter recovers the SFT reference used for KL.')}

  <p>The useful mental shape is a narrow corridor. $A$ first compresses a planner feature
  from $d_{{\mathrm{{in}}}}$ coordinates into only $r$ coordinates; $B$ expands that compact
  correction back to $d_{{\mathrm{{out}}}}$. The base transformation $W$ remains the wide,
  frozen road. The adapter can steer the output, but only through an $r$-dimensional subspace.</p>
  <p>For a frozen linear layer $W$:</p>
  <p>$$W' = W + \\frac{{\\alpha}}{{r}} B A,\\quad
     B\\in\\mathbb{{R}}^{{d_{{\\mathrm{{out}}}}\\times r}},\\;
     A\\in\\mathbb{{R}}^{{r\\times d_{{\\mathrm{{in}}}}}}$$</p>

  {code_figure(
    LORA_PATH,
    CODE_LORA_FWD,
    'Forward pass of LoRALinear. base stays requires_grad=False; lora_B is init ~ N(0,1e-3) '
    '(zero-init killed GRPO/KL at step 0).',
    (
      ('out = self.base(x)', 'frozen route W(x)', 'slate'),
      ('lora_out = self.dropout', 'low-rank residual BAx', 'teal'),
      ('out = out + self.scale', 'merge without replacing W', 'copper'),
    ))}

  <h3>Where we attach LoRA</h3>
  <ul>
    <li><code>mlp_fuser.0</code> — fuses trajectory / track / command</li>
    <li>Decoder ×3: <code>linear1/2</code>, <code>self_attn.out_proj</code>, <code>multihead_attn.out_proj</code></li>
    <li><code>reg_branch</code> — predicts waypoint-increment means $\\mu$</li>
  </ul>
  <p><code>bev_adapter</code> stays in the forward path but is <strong>frozen and LoRA-free</strong>,
  so the reference policy (LoRA off) matches deployed SFT {C_UNIAD}.</p>
  <p class="section-bridge"><span>Thread continues</span>LoRA gives the planner a narrow steering
  surface. GRPO turns that surface into a distribution over complete futures and asks which branch is better.</p>
</section>
'''


def _pick_waypoint_samples(waypoint_data: dict | None, prefer=(96, 8, 240, 128)):
    if not waypoint_data or not waypoint_data.get('samples'):
        return []
    by_idx = {s['sample_index']: s for s in waypoint_data['samples']}
    picked = []
    for idx in prefer:
        if idx in by_idx:
            picked.append(by_idx[idx])
    if len(picked) < 2:
        # fallback: best + worst by GRPO mean ADE
        ranked = sorted(
            waypoint_data['samples'],
            key=lambda s: s['metrics']['ade_grpo_mean'])
        picked = [ranked[0], ranked[-1]] if len(ranked) >= 2 else ranked
    return picked[:3]


def render_rollout_gallery(waypoint_data: dict | None) -> str:
    """Embed real GT / SFT / GRPO-mean / G-sample SVGs into the theory section."""
    samples = _pick_waypoint_samples(waypoint_data)
    if not samples:
        return (
            '<p class="lede">Waypoint export missing — run '
            '<code>tools/export_planner_waypoints.py</code> to embed live rollouts here.</p>'
        )

    cards = ''
    for rec in samples:
        m = rec['metrics']
        idx = rec['sample_index']
        tag = 'easy fit' if m['ade_grpo_mean'] < 1.0 else (
            'hard outlier' if m['ade_grpo_mean'] > 5.0 else 'typical')
        cards += f'''<figure class="wp-figure rollout-live">
          {rec['svg']}
          <figcaption>
            <strong>Live rollout · sample {idx}</strong>
            <span class="pill">{esc(tag)}</span><br/>
            ADE: SFT {m['ade_sft']:.2f} m → GRPO mean {m['ade_grpo_mean']:.2f} m ·
            min sample {m['min_sample_ade']:.2f} m · mean sample {m['mean_sample_ade']:.2f} m
          </figcaption>
        </figure>'''

    return f'''<div class="rollout-gallery">
  <p class="viz-lead">Real open-loop rollouts from the phase4 checkpoint (same legend as §11):
  green = GT, gray dashed = SFT, blue = GRPO mean $\\mu$, purple dashed = $G$ stochastic samples.
  Notice how purple samples can hug GT even when the blue mean is off — that is exactly what
  grouped rewards are intended to prefer. The campaign audit in §4.6 shows why that intent must be
  separated from the gradient path actually observed.</p>
  <div class="wp-grid">{cards}</div>
</div>'''


def render_interactive_curriculum_section(data: dict) -> str:
    """Interactive Chart.js panels for curriculum knobs + mean-path ADE."""
    phases = data.get('phases', [])
    fit = data.get('fit_campaign') or {}
    labels = []
    g_vals, rank_vals, aux_vals, kl_vals, clip_vals = [], [], [], [], []
    for p in phases:
        cfg = p.get('grpo_cfg') or {}
        if not cfg:
            continue
        labels.append(p['meta']['title'].replace('Phase ', 'P'))
        g_vals.append(cfg.get('num_samples'))
        rank_vals.append(cfg.get('lora_rank'))
        aux_vals.append(cfg.get('aux_loss_weight'))
        kl_vals.append(cfg.get('kl_coef'))
        clip_vals.append(cfg.get('clip_eps'))

    fit_labels, fit_mean, fit_med, fit_max = [], [], [], []
    for rnd in fit.get('rounds', []):
        m = rnd.get('metrics') or {}
        if m.get('status') != 'ok':
            continue
        fit_labels.append(rnd['phase'].replace('phase', 'p').replace('_', ' '))
        fit_mean.append(m['mean_ade'])
        fit_med.append(m.get('median_ade'))
        fit_max.append(m['max_ade'])

    payload = json.dumps({
        'labels': labels,
        'g': g_vals,
        'rank': rank_vals,
        'aux': aux_vals,
        'kl': kl_vals,
        'clip': clip_vals,
        'fit_labels': fit_labels,
        'fit_mean': fit_mean,
        'fit_med': fit_med,
        'fit_max': fit_max,
    })
    return f'''
<section id="interactive">
  <h2>6c. Read the curriculum as signal allocation</h2>
  <p>Thinking Machines–style exploration of the knobs we actually swept across phases.
  Hover a point to read exact values. These are not a full factorial rank×G grid (that is
  future work on trainval), but they show how the curriculum moves $G$, rank, $\\lambda$,
  $\\beta$, and $\\varepsilon$ as we go from smoke → full-mini sample search → mean-path GT fit.</p>

  <div class="chart-row two">
    <div>
      <h4>Group size $G$ &amp; LoRA rank</h4>
      <canvas id="chart_curriculum_capacity" height="160"></canvas>
    </div>
    <div>
      <h4>Loss dials: aux $\\lambda$, KL $\\beta$, clip $\\varepsilon$</h4>
      <canvas id="chart_curriculum_dials" height="160"></canvas>
    </div>
  </div>

  <div class="chart-row two">
    <div>
      <h4>Mean-path ADE after GT-fit phases (12 eval frames)</h4>
      <canvas id="chart_fit_ade" height="160"></canvas>
    </div>
    <div>
      <h4>Per-sample GRPO mean ADE (live waypoint export)</h4>
      <canvas id="chart_sample_ade" height="160"></canvas>
    </div>
  </div>

  <p class="callout"><strong>How to read this.</strong>
  Capacity ($G$, rank) peaks at phase3 for sample-best hunting; GT-fit phases raise
  $\\lambda$ and shrink $\\varepsilon$/exploration. The right-hand ADE strip shows the
  remaining hard outliers (often idx 240 / 280) that dominate <em>mean</em> ADE even when
  the median is already near 1&nbsp;m.</p>

  <script type="application/json" id="curriculum-data">{payload}</script>
</section>
'''


def render_grpo_deep_dive_section(
    waypoint_data: dict | None = None,
    policy_audit: dict | None = None,
) -> str:
    gallery = render_rollout_gallery(waypoint_data)
    audit = policy_audit or {}
    ratio_min = audit.get('ppo_ratio_min')
    ratio_max = audit.get('ppo_ratio_max')
    clip_max = audit.get('clip_fraction_max')
    max_loss = audit.get('max_abs_loss_grpo')
    audit_html = ''
    if ratio_min is not None:
        audit_html = f'''
  <aside class="method-audit">
    <p class="audit-eyebrow">Campaign audit · {audit.get('num_logged_steps', 0):,} logged steps</p>
    <h4>The clip never activated in this run.</h4>
    <div class="audit-grid">
      <div><span>$r$ range</span><strong>{ratio_min:.3f}–{ratio_max:.3f}</strong></div>
      <div><span>max clip fraction</span><strong>{clip_max:.3f}</strong></div>
      <div><span>max $|L_{{\mathrm{{GRPO}}}}|$</span><strong>{max_loss:.2e}</strong></div>
    </div>
    <p><code>old_log_prob</code> is produced by the same forward pass as
    <code>new_log_prob</code> and then detached. Numerically, that makes $r=1$ when the loss is
    constructed; the logs confirm it at every recorded step. With reparameterized, non-detached
    actions, an isolated synthetic backward pass gives no measurable LoRA gradient from
    $L_{{\mathrm{{GRPO}}}}$ (only a tiny <code>log_std</code> gradient).</p>
    <p><strong>Interpretation:</strong> the campaign is evidence for planner-only LoRA post-training
    with grouped rewards, reference regularization, and a dominant mean-path auxiliary loss. It is
    <em>not</em> evidence that PPO clipping caused the improvement. A strict follow-up should cache a
    behavior-policy snapshot and stop gradients through sampled actions and advantages before replaying
    multiple policy updates.</p>
  </aside>'''
    return f'''
<section id="theory-grpo">
  {narrative_spine(3, 'Branch one frozen scene into several futures; compare them before learning.')}
  <h2>4. Explore futures, then turn preference into a gradient</h2>
  <p>Group Relative Policy Optimization {C_GRPO}{C_TRL} lets us improve a planner with
  reinforcement learning <em>without</em> a value network. We treat each nuScenes frame
  {C_NUSC} as a contextual bandit: one state, $G$ sampled trajectories, group-normalized
  advantages, PPO-style clipping {C_PPO}, and a LoRA-off SFT reference for KL.</p>

  {figure_svg(svg_mdp_waypoints(),
    'MDP → bandit mapping for open-loop waypoint planning. The whole 6-step trajectory is one action.')}

  <h3>4.1 Why GRPO (not L2-only, not full PPO)?</h3>
  <ul>
    <li>Supervised ADE fits the <em>mean</em> expert path — no comparison among futures.</li>
    <li>PPO needs $V(s)$; GRPO uses the <em>group mean reward</em> as baseline {C_GRPO}.</li>
    <li>Rewards can blend ADE / FDE / collision / comfort in one scalar.</li>
  </ul>

  <h3>4.2 State, action, policy</h3>
  <table class="kv">
    <thead><tr><th>Object</th><th>Symbol</th><th>Code / tensor</th></tr></thead>
    <tbody>
      <tr><td>State</td><td>$s$</td>
        <td><code>bev_embed, bev_pos, sdc_*_query, command</code> (backbone <code>no_grad</code>)</td></tr>
      <tr><td>Action</td><td>$a={{\\Delta_t}}_{{t=1}}^{{6}}$</td>
        <td>increments $[B,G,6,2]$; $\\tau=\\mathrm{{cumsum}}(\\Delta)$</td></tr>
      <tr><td>Policy</td><td>$\\pi_\\theta(a\\mid s)$</td>
        <td>diag-Gaussian; $\\mu=$ <code>reg_branch</code>, $\\sigma=$ <code>log_std.exp()</code></td></tr>
      <tr><td>Reference</td><td>$\\pi_{{\\mathrm{{ref}}}}$</td>
        <td>same head, <code>set_planning_head_lora_enabled(False)</code></td></tr>
      <tr><td>Deploy</td><td>$\\mu(s)$</td>
        <td><code>forward()</code> — no sampling</td></tr>
    </tbody>
  </table>

  <p>$$\\Delta^{{(g)}}=\\mu+\\sigma\\odot\\varepsilon^{{(g)}},\\quad
     \\varepsilon^{{(g)}}\\sim\\mathcal{{N}}(0,I),\\quad
     \\tau^{{(g)}}=\\mathrm{{cumsum}}(\\Delta^{{(g)}})$$</p>

  {figure_svg(svg_policy_tensor_anatomy(),
    'The action tensor is not six absolute map points. It is six local 2D increments. '
    'Cumulative summation gives each sample its visible path; only the blue mean path ships.')}

  {code_figure(
    HEAD_PATH,
    CODE_SAMPLE,
    'Gaussian rollout over increments — matches UniAD’s native cumsum parameterization.',
    (
      ('noise = torch.randn', 'G independent noises', 'purple'),
      ('std = log_std.exp()', 'learned exploration scale', 'copper'),
      ('increments =', 'reparameterized action', 'teal'),
    ))}

  <h3>4.3 Rollout pipeline (the interesting part)</h3>
  <p>Yes: <strong>run UniAD once → define $s$ → encode <code>plan_query</code> → sample
  $G$ noisy trajectories → reward → group advantages → losses.</strong>
  The backbone is <em>not</em> re-executed per sample.</p>

  {figure_svg(svg_rollout_pipeline(),
    'Open-loop GRPO rollout. Purple dashed = G samples; blue = deterministic mean μ used at deploy.')}

  <h4>Live examples from our checkpoint</h4>
  {gallery}

  {code_figure(
    HEAD_PATH + ' · forward_train',
    CODE_TRAIN,
    'End-to-end training step. Steps ④–⑦ are cheap relative to frozen perception.',
    (
      ('_encode_plan_query', 'encode state once', 'slate'),
      ('_sample_increments', 'branch into G futures', 'purple'),
      ('self.planner_reward', 'measure each future', 'copper'),
      ('compute_group_advantages', 'compare within group', 'teal'),
      ('losses = dict', 'join learning signals', 'blue'),
    ))}

  <h3>4.4 Reward function</h3>
  <p>For sample $g$, GT path $\\tau^{{\\star}}$, mask $m_t$:</p>
  <p>$$
  \\mathrm{{ADE}}_g=\\frac{{1}}{{\\sum_t m_t}}\\sum_t m_t
  \\left\\|\\tau^{{(g)}}_t-\\tau^{{\\star}}_t\\right\\|_2
  $$</p>
  <p>$$
  \\mathrm{{FDE}}_g=
  \\left\\|\\tau^{{(g)}}_{{t_{{\\mathrm{{last}}}}}}
  -\\tau^{{\\star}}_{{t_{{\\mathrm{{last}}}}}}\\right\\|_2
  $$</p>
  <p>$$
  \\mathrm{{Comfort}}_g=
  \\mathrm{{mean}}_{{t\\ge 3}}
  \\left\\|\\Delta_t-2\\Delta_{{t-1}}+\\Delta_{{t-2}}\\right\\|_2^{{2}}
  $$</p>
  <p>$$
  R_g=-w_{{\\mathrm{{ade}}}}\\mathrm{{ADE}}_g
  -w_{{\\mathrm{{fde}}}}\\mathrm{{FDE}}_g
  -w_{{\\mathrm{{col}}}}\\mathrm{{Collision}}_g
  -w_{{\\mathrm{{com}}}}\\mathrm{{Comfort}}_g
  $$</p>

  {figure_svg(svg_reward_geometry(),
    'ADE, FDE, occupancy collision, and comfort are four measurements on one sampled path—not '
    'four unrelated objectives. Their weighted negative sum is the scalar used for ranking.')}

  {code_figure(
    LOSS_PATH + ' · PlannerReward',
    CODE_REWARD,
    'Higher reward is better. Weights are phase-dependent (see §6b).',
    (
      ('ade =', 'average path gap', 'teal'),
      ('fde =', 'last-point gap', 'blue'),
      ('comfort =', 'second-difference penalty', 'copper'),
      ('reward =', 'four rulers → one rank', 'purple'),
    ))}

  <p class="insight"><strong>minADE in logs</strong> =
  $\\mathbb{{E}}_b[\\min_g\\mathrm{{ADE}}_{{b,g}}]$ (best sample).
  <strong>Deployed ADE</strong> uses $\\mu$ — a different statistic.</p>

  <h3>4.5 Group-relative advantages</h3>
  <p>Per batch row, over the $G$ samples {C_GRPO}:</p>
  <p>$$
  \\hat A_{{b,g}}=
  \\frac{{R_{{b,g}}-\\mathrm{{mean}}_{{g'}}R_{{b,g'}}}}
       {{\\mathrm{{std}}_{{g'}}R_{{b,g'}}+\\varepsilon}}
  $$</p>

  {figure_svg(svg_group_advantage(),
    'Group mean is a free baseline: better-than-average trajectories get Â&gt;0, worse get Â&lt;0.')}

  {code_figure(
    LOSS_PATH,
    CODE_ADV,
    'Normalize over dim=1 (group). No learned V(s).',
    (
      ('adv = reward - reward.mean', 'subtract group baseline', 'teal'),
      ('adv = adv /', 'normalize local scale', 'copper'),
      ('return adv', 'relative preference', 'purple'),
    ))}

  <h3>4.6 Clipped surrogate (PPO-style)</h3>
  <p>Importance ratio $r=\\exp(\\log\\pi_\\theta-\\log\\pi_{{\\mathrm{{old}}}})$ with
  $\\log\\pi_{{\\mathrm{{old}}}}$ detached {C_PPO}:</p>
  <p>$$
  \\mathcal{{L}}_{{\\mathrm{{GRPO}}}}=-\\mathbb{{E}}\\big[
  \\min\\big(r\\hat A,\\;
  \\mathrm{{clip}}(r,1-\\varepsilon,1+\\varepsilon)\\hat A\\big)\\big]
  $$</p>

  {figure_svg(svg_clip_ratio(),
    'When Â&gt;0, the objective stops rising past r=1+ε — a trust region on LoRA updates.')}

  {code_figure(
    LOSS_PATH,
    CODE_CLIP,
    'clip_eps shrinks from 0.2 (smoke) → 0.05 (GT-anchor) as we move to near-imitation.',
    (
      ('ratio = torch.exp', 'current ÷ behavior', 'purple'),
      ('surr2 = torch.clamp', 'trust-region boundary', 'copper'),
      ('loss = -torch.min', 'pessimistic objective', 'teal'),
    ))}

  {audit_html}

  <h3>4.7 Reference KL to SFT</h3>
  <p>Disable LoRA → reference mean equals frozen stage-2 planner:</p>
  <p>$$
  \\mathcal{{L}}_{{\\mathrm{{KL}}}}=\\beta\\,
  \\mathbb{{E}}[\\log\\pi_{{\\mathrm{{ref}}}}-\\log\\pi_\\theta]
  $$</p>

  {figure_svg(svg_reference_kl(),
    'Reference, behavior, and current policy are conceptually different distributions. '
    'The campaign used one forward pass for old and new log-probabilities, collapsing their ratio to one.')}

  {code_figure(
    LOSS_PATH,
    CODE_KL,
    'β=kl_coef. Large in phase3 (stay near SFT); tiny in phase6 (chase GT mean path).',
    (
      ('log_prob_ref - log_prob', 'sampled reference gap', 'copper'),
      ('return kl.mean()', 'Monte Carlo estimate', 'teal'),
    ))}

  <p class="issue"><strong>Caveat:</strong> this MC estimate can go negative when
  $\\pi_\\theta$ is denser than $\\pi_{{\\mathrm{{ref}}}}$ on samples — consider a KL floor
  for trainval.</p>

  <h3>4.8 Total loss</h3>
  <p>$$
  \\mathcal{{L}}=
  \\mathcal{{L}}_{{\\mathrm{{GRPO}}}}
  +\\mathcal{{L}}_{{\\mathrm{{KL}}}}
  +\\lambda\\,\\mathrm{{PlanningLoss}}(\\mathrm{{cumsum}}(\\mu),\\tau^{{\\star}})
  $$</p>
  {figure_svg(svg_total_loss_gradient(),
    'The full learning circuit. All three loss terms meet at L, but autograd can update only '
    'the LoRA matrices and log σ; the frozen UniAD representation is a hard stop.')}
  <p>Gradients: LoRA $\\{{A,B\\}}$ + <code>log_std</code> only. Curriculum dials
  $(\\lambda,\\beta,G,\\varepsilon)$ are documented in <a href="#phase-design">§6b</a>.</p>
  <p class="section-bridge"><span>Thread continues</span>The equations now form one circuit. The next
  section follows that circuit in repository order before the experiment changes any of its dials.</p>
</section>
'''


__all__ = [
    'render_grpo_deep_dive_section',
    'render_lora_theory_section',
    'render_interactive_curriculum_section',
    'render_references',
]
