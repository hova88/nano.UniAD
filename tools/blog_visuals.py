"""SVG diagrams, code-figure helpers, and citation HTML for the planner GRPO blog."""

from __future__ import annotations

import ast
import html
import io
import keyword
import os
import token
import tokenize


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def esc(x: str) -> str:
    return html.escape(str(x))


def _highlight_python(source: str, focus_terms=()) -> str:
    """Render dependency-free, line-addressable Python source.

    Keeping this in the report generator avoids shipping a client-side highlighter and
    makes every generated code figure deterministic and fully offline.
    """
    lines = source.splitlines()
    classes = [[''] * len(line) for line in lines]
    token_classes = {
        token.STRING: 'syn-string',
        token.NUMBER: 'syn-number',
        token.COMMENT: 'syn-comment',
        token.OP: 'syn-op',
    }
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            kind, text_value, start, end, _ = tok
            css = token_classes.get(kind, '')
            if kind == token.NAME:
                if keyword.iskeyword(text_value):
                    css = 'syn-keyword'
                elif text_value in {
                    'self', 'True', 'False', 'None', 'len', 'max', 'min', 'float',
                    'torch', 'math', 'super', 'dict', 'tuple', 'int', 'bool',
                }:
                    css = 'syn-builtin'
            if not css or start[0] <= 0:
                continue
            first_row, last_row = start[0] - 1, end[0] - 1
            for row in range(first_row, min(last_row + 1, len(lines))):
                left = start[1] if row == first_row else 0
                right = end[1] if row == last_row else len(lines[row])
                for col in range(left, min(right, len(lines[row]))):
                    classes[row][col] = css
    except (IndentationError, tokenize.TokenError):
        pass

    rendered = []
    for line_no, line in enumerate(lines, start=1):
        spans = []
        start = 0
        current = classes[line_no - 1][0] if line else ''
        for col in range(1, len(line) + 1):
            next_class = classes[line_no - 1][col] if col < len(line) else None
            if next_class != current:
                chunk = esc(line[start:col])
                spans.append(f'<span class="{current}">{chunk}</span>' if current else chunk)
                start, current = col, next_class
        focus = next(
            ((label, tone) for needle, label, tone in focus_terms if needle in line),
            None,
        )
        focus_class = f' focus-line focus-{focus[1]}' if focus else ''
        label = (
            f'<span class="code-callout">{esc(focus[0])}</span>' if focus else ''
        )
        rendered.append(
            f'<span class="code-row{focus_class}"><span class="line-no">{line_no}</span>'
            f'<span class="line-source">{"".join(spans) or " "}</span>{label}</span>'
        )
    return ''.join(rendered)


def code_figure(path: str, code: str, caption: str = '', focus_terms=()) -> str:
    """Annotated repository source with deterministic syntax highlighting."""
    cap = f'<figcaption>{esc(caption)}</figcaption>' if caption else ''
    highlighted = _highlight_python(code, focus_terms)
    return f'''<figure class="code-fig">
  <div class="code-chrome">
    <span class="window-dots" aria-hidden="true"><i></i><i></i><i></i></span>
    <span class="code-path">{esc(path)}</span>
    <span class="code-language">PYTHON · REPOSITORY SOURCE</span>
  </div>
  <div class="code-scroll"><code>{highlighted}</code></div>
  {cap}
</figure>'''


def figure_svg(svg: str, caption: str) -> str:
    return f'''<figure class="viz-fig">
  {svg}
  <figcaption>{caption}</figcaption>
</figure>'''


def narrative_spine(active: int, note: str = '') -> str:
    """A repeated visual index that keeps the article on one causal thread."""
    stages = (
        ('01', 'Freeze', 'state'),
        ('02', 'Adapt', 'LoRA'),
        ('03', 'Explore', 'G futures'),
        ('04', 'Learn', 'reward'),
        ('05', 'Deploy', 'mean μ'),
    )
    items = []
    for idx, (number, verb, noun) in enumerate(stages, start=1):
        state = ' is-active' if idx == active else (' is-done' if idx < active else '')
        items.append(
            f'<li class="{state.strip()}"><span>{number}</span><strong>{verb}</strong>'
            f'<small>{noun}</small></li>'
        )
    note_html = f'<p>{esc(note)}</p>' if note else ''
    return f'''<aside class="narrative-spine" aria-label="Article throughline">
  <ol>{''.join(items)}</ol>{note_html}
</aside>'''


def svg_hero_planner() -> str:
    """Editorial hero: frozen context, low-rank update, grouped futures."""
    cells = []
    for row in range(7):
        for col in range(9):
            tone = '#0f6b5c' if (row + 2 * col) % 7 == 0 else '#d9d2c8'
            opacity = '0.82' if tone == '#0f6b5c' else '0.72'
            cells.append(
                f'<rect x="{48 + col * 17}" y="{55 + row * 17}" width="10" height="10" '
                f'rx="1" fill="{tone}" opacity="{opacity}"/>'
            )
    matrix = ''.join(cells)
    paths = ''
    for idx, offset in enumerate((-24, -14, -5, 7, 17, 28)):
        color = '#7c3aed' if idx != 2 else '#2563eb'
        dash = 'stroke-dasharray="5 5" opacity="0.46"' if idx != 2 else ''
        paths += (
            f'<path d="M548 160 C590 {142 + offset}, 640 {120 + offset}, 704 {78 + offset}" '
            f'fill="none" stroke="{color}" stroke-width="{3 if idx == 2 else 2}" {dash}/>'
        )
    return f'''<svg viewBox="0 0 780 260" xmlns="http://www.w3.org/2000/svg"
  class="hero-svg" role="img" aria-label="Frozen UniAD context, LoRA update, and grouped planner rollouts">
  <rect width="780" height="260" fill="#f7f4ef"/>
  <g>{matrix}</g>
  <text x="124" y="204" text-anchor="middle" class="hero-label">FROZEN CONTEXT</text>
  <text x="124" y="224" text-anchor="middle" class="hero-note">BEV · queries · command</text>
  <path d="M218 127 H276" stroke="#6b6560" stroke-width="1.3"/>
  <path d="M268 121 L278 127 L268 133" fill="none" stroke="#6b6560" stroke-width="1.3"/>
  <g transform="translate(308 45)">
    <rect x="0" y="18" width="34" height="128" fill="#f4d8c9" stroke="#c45c26"/>
    <rect x="54" y="48" width="128" height="34" fill="#d9eee9" stroke="#0f6b5c"/>
    <text x="17" y="86" text-anchor="middle" class="hero-math">B</text>
    <text x="118" y="70" text-anchor="middle" class="hero-math">A</text>
    <text x="92" y="172" text-anchor="middle" class="hero-label">LOW-RANK UPDATE</text>
    <text x="92" y="192" text-anchor="middle" class="hero-note">W + (α/r)BA</text>
  </g>
  <path d="M500 127 H538" stroke="#6b6560" stroke-width="1.3"/>
  <path d="M530 121 L540 127 L530 133" fill="none" stroke="#6b6560" stroke-width="1.3"/>
  <g>{paths}</g>
  <circle cx="548" cy="160" r="5" fill="#1a1714"/>
  <path d="M548 160 C590 137,640 115,704 83" fill="none" stroke="#0f6b5c" stroke-width="2.5"/>
  <text x="646" y="204" text-anchor="middle" class="hero-label">GROUPED FUTURES</text>
  <text x="646" y="224" text-anchor="middle" class="hero-note">G samples · deploy μ</text>
</svg>'''


def cite(key: str, label: str, url: str) -> str:
    return (
        f'<sup class="cite"><a href="#ref-{esc(key)}" '
        f'title="{esc(label)}">[{esc(key)}]</a></sup>'
    )


def source_block(path: str, qualname: str) -> str:
    """Return an exact function/method block from repository source."""
    full_path = os.path.join(REPO_ROOT, path)
    with open(full_path) as handle:
        source = handle.read()
    tree = ast.parse(source)
    parts = qualname.split('.')
    nodes = tree.body
    target = None
    for part in parts:
        target = next(
            (node for node in nodes if getattr(node, 'name', None) == part),
            None,
        )
        if target is None:
            raise ValueError(f'Cannot find {qualname!r} in {path}')
        nodes = getattr(target, 'body', [])
    lines = source.splitlines()
    return '\n'.join(lines[target.lineno - 1:target.end_lineno])


REFERENCES = [
    ('lora', 'Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, ICLR 2022',
     'https://arxiv.org/abs/2106.09685'),
    ('lora-noregret', 'Thinking Machines Lab, LoRA Without Regret, 2025',
     'https://thinkingmachines.ai/blog/lora/'),
    ('grpo', 'Shao et al., DeepSeekMath: Pushing the Limits of Mathematical Reasoning '
     'via Reinforcement Learning of Process Supervision / GRPO, 2024',
     'https://arxiv.org/abs/2402.03300'),
    ('ppo', 'Schulman et al., Proximal Policy Optimization Algorithms, 2017',
     'https://arxiv.org/abs/1707.06347'),
    ('uniad', 'Hu et al., Planning-oriented Autonomous Driving (UniAD), CVPR 2023',
     'https://arxiv.org/abs/2212.10156'),
    ('mmdet3d', 'OpenMMLab, MMDetection3D',
     'https://github.com/open-mmlab/mmdetection3d'),
    ('nuscenes', 'Caesar et al., nuScenes: A multimodal dataset for autonomous driving, CVPR 2020',
     'https://arxiv.org/abs/1903.11027'),
    ('trl', 'Hugging Face TRL — Group Relative Policy Optimization docs',
     'https://huggingface.co/docs/trl/main/en/grpo_trainer'),
]


def render_references() -> str:
    items = ''.join(
        f'<li id="ref-{esc(k)}"><a class="ref-back" href="#top" aria-label="Back to article">↑</a> '
        f'<strong>[{esc(k)}]</strong> '
        f'<a href="{esc(u)}" target="_blank" rel="noopener">{esc(label)}</a></li>'
        for k, label, u in REFERENCES
    )
    return f'''<section id="references">
  <h2>References</h2>
  <ol class="refs">{items}</ol>
</section>'''


def svg_lora_update() -> str:
    cells = ''.join(
        f'<rect x="{58 + col * 11}" y="{86 + row * 11}" width="7" height="7" fill="#{"b7b0a8" if (row + col) % 3 else "817970"}"/>'
        for row in range(9) for col in range(11)
    )
    return f'''<svg viewBox="0 0 760 320" xmlns="http://www.w3.org/2000/svg" class="viz-svg concept-svg" role="img" aria-label="LoRA as a narrow trainable correction beside a frozen matrix">
  <defs><marker id="lora-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#746c65"/></marker></defs>
  <rect width="760" height="320" fill="#fbf8f3"/>
  <text x="42" y="30" class="sv-kicker">THE GEOMETRY OF A LOW-RANK UPDATE</text>
  <text x="42" y="51" class="sv-title">A wide frozen map with one narrow trainable corridor</text>
  <g>{cells}</g>
  <text x="118" y="205" text-anchor="middle" class="sv-math">W</text>
  <text x="118" y="224" text-anchor="middle" class="sv-note">dout × din · frozen</text>
  <path d="M190 142 H229" stroke="#746c65" marker-end="url(#lora-arrow)"/>
  <text x="209" y="131" text-anchor="middle" class="sv-note">+</text>
  <g transform="translate(246 72)">
    <rect x="0" y="0" width="34" height="128" fill="#f4d8c9" stroke="#c45c26"/>
    <g stroke="#d88b63" opacity=".7"><line x1="11" y2="128" x2="11"/><line x1="22" y2="128" x2="22"/></g>
    <text x="17" y="151" text-anchor="middle" class="sv-math">B</text>
    <text x="17" y="169" text-anchor="middle" class="sv-note">dout × r</text>
    <text x="59" y="68" class="sv-math">×</text>
    <rect x="88" y="47" width="128" height="34" fill="#d7e9e4" stroke="#0f6b5c"/>
    <g stroke="#85bbb0" opacity=".7"><line y1="58" x2="128" y2="58" x1="88"/><line y1="69" x2="216" y2="69" x1="88"/></g>
    <text x="152" y="105" text-anchor="middle" class="sv-math">A</text>
    <text x="152" y="123" text-anchor="middle" class="sv-note">r × din</text>
    <path d="M17 13 C48 -10 105 -10 152 35" fill="none" stroke="#c45c26" stroke-dasharray="3 3"/>
    <text x="84" y="-12" text-anchor="middle" class="sv-kicker" fill="#c45c26">BOTTLENECK r ≪ d</text>
  </g>
  <path d="M492 142 H536" stroke="#746c65" marker-end="url(#lora-arrow)"/>
  <rect x="550" y="82" width="166" height="120" rx="2" fill="#fffdf9" stroke="#0f6b5c"/>
  <text x="633" y="117" text-anchor="middle" class="sv-kicker" fill="#0f6b5c">COMPOSED OUTPUT</text>
  <text x="633" y="149" text-anchor="middle" class="sv-math">W′x = Wx + α/r · BAx</text>
  <line x1="571" y1="165" x2="695" y2="165" stroke="#e4ddd3"/>
  <text x="633" y="187" text-anchor="middle" class="sv-note">disable BA → exact SFT reference</text>
  <g transform="translate(49 276)"><line x2="74" stroke="#817970" stroke-width="4"/><text x="84" y="4" class="sv-note">knowledge retained in W</text>
  <line x1="293" x2="367" stroke="#0f6b5c" stroke-width="4"/><text x="377" y="4" class="sv-note">planner correction learned in A,B</text></g>
</svg>'''


def svg_rollout_pipeline() -> str:
    return '''<svg viewBox="0 0 760 340" xmlns="http://www.w3.org/2000/svg" class="viz-svg" role="img" aria-label="GRPO rollout pipeline">
  <rect width="760" height="340" fill="#faf8f5"/>
  <!-- step 1 -->
  <rect x="24" y="24" width="160" height="70" rx="6" fill="#1c1917"/>
  <text x="104" y="52" text-anchor="middle" font-size="11" fill="#a8a29e">① once / batch</text>
  <text x="104" y="74" text-anchor="middle" font-size="13" fill="#fafaf9" font-family="Georgia,serif">Frozen UniAD</text>
  <!-- arrow -->
  <path d="M184 59 H220" stroke="#1c1917" stroke-width="1.5" marker-end="url(#arr2)"/>
  <defs><marker id="arr2" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#1c1917"/></marker></defs>
  <!-- state -->
  <rect x="220" y="24" width="140" height="70" rx="6" fill="#fff" stroke="#1c1917" stroke-width="1.5"/>
  <text x="290" y="52" text-anchor="middle" font-size="11" fill="#78716c">② state s</text>
  <text x="290" y="74" text-anchor="middle" font-size="12" fill="#1c1917">BEV + queries</text>
  <path d="M360 59 H396" stroke="#1c1917" stroke-width="1.5" marker-end="url(#arr2)"/>
  <!-- encode -->
  <rect x="396" y="24" width="150" height="70" rx="6" fill="#fff7ed" stroke="#c2410c" stroke-width="1.5"/>
  <text x="471" y="52" text-anchor="middle" font-size="11" fill="#c2410c">③ LoRA encode</text>
  <text x="471" y="74" text-anchor="middle" font-size="12" fill="#9a3412">plan_query → μ,σ</text>
  <path d="M546 59 H582" stroke="#1c1917" stroke-width="1.5" marker-end="url(#arr2)"/>
  <!-- sample -->
  <rect x="582" y="24" width="154" height="70" rx="6" fill="#ecfdf5" stroke="#047857" stroke-width="1.5"/>
  <text x="659" y="52" text-anchor="middle" font-size="11" fill="#047857">④ sample G</text>
  <text x="659" y="74" text-anchor="middle" font-size="12" fill="#065f46">Δ = μ + σ⊙ε</text>

  <!-- fan-out trajectories -->
  <text x="380" y="130" text-anchor="middle" font-size="12" fill="#57534e" font-family="Georgia,serif">Open-loop rollouts (same s — backbone not re-run)</text>
  <!-- trajectories as polylines -->
  <g stroke-width="2" fill="none">
    <polyline points="80,200 140,180 200,190 260,160 320,170 380,150" stroke="#a78bfa" stroke-dasharray="4 3" opacity="0.7"/>
    <polyline points="80,200 145,195 205,185 265,175 325,165 385,155" stroke="#8b5cf6" stroke-dasharray="4 3" opacity="0.55"/>
    <polyline points="80,200 150,210 210,200 270,195 330,185 390,175" stroke="#7c3aed" stroke-dasharray="4 3" opacity="0.45"/>
    <polyline points="80,200 142,170 198,155 255,140 318,130 380,120" stroke="#6d28d9" stroke-dasharray="4 3" opacity="0.8"/>
    <polyline points="80,200 148,205 210,215 275,220 340,210 400,200" stroke="#5b21b6" stroke-dasharray="4 3" opacity="0.4"/>
  </g>
  <!-- mean path -->
  <polyline points="80,200 145,188 208,178 268,168 328,158 388,148" stroke="#1d4ed8" stroke-width="3" fill="none"/>
  <circle cx="80" cy="200" r="5" fill="#1c1917"/>
  <text x="90" y="220" font-size="10" fill="#57534e">ego</text>
  <text x="400" y="140" font-size="11" fill="#1d4ed8">μ (deploy)</text>
  <text x="400" y="195" font-size="11" fill="#6d28d9">G samples</text>

  <!-- reward box -->
  <rect x="480" y="150" width="120" height="88" rx="6" fill="#fff" stroke="#1c1917" stroke-width="1.5"/>
  <text x="540" y="180" text-anchor="middle" font-size="12" font-family="Georgia,serif" fill="#1c1917">⑤ Reward</text>
  <text x="540" y="200" text-anchor="middle" font-size="10" fill="#78716c">ADE·FDE</text>
  <text x="540" y="216" text-anchor="middle" font-size="10" fill="#78716c">col·comfort</text>
  <!-- adv -->
  <rect x="620" y="150" width="120" height="88" rx="6" fill="#fef3c7" stroke="#b45309" stroke-width="1.5"/>
  <text x="680" y="185" text-anchor="middle" font-size="12" font-family="Georgia,serif" fill="#92400e">⑥ Group Â</text>
  <text x="680" y="208" text-anchor="middle" font-size="10" fill="#b45309">(R−μ)/σ</text>

  <text x="380" y="310" text-anchor="middle" font-size="12" fill="#57534e">⑦ L = clipped GRPO(r, Â) + β KL_ref + λ ADE(μ)</text>
</svg>'''


def svg_group_advantage() -> str:
    return '''<svg viewBox="0 0 720 260" xmlns="http://www.w3.org/2000/svg" class="viz-svg" role="img" aria-label="Group relative advantage">
  <rect width="720" height="260" fill="#faf8f5"/>
  <text x="360" y="28" text-anchor="middle" font-size="13" font-family="Georgia,serif" fill="#1c1917">Same state s — group of G rewards → zero-mean unit-scale advantages</text>
  <!-- reward bars -->
  <text x="120" y="55" text-anchor="middle" font-size="11" fill="#78716c">Rewards R_g</text>
  <g transform="translate(40,70)">
    <rect x="0" y="40" width="36" height="80" fill="#86efac"/><text x="18" y="130" text-anchor="middle" font-size="10">g1</text>
    <rect x="50" y="70" width="36" height="50" fill="#bbf7d0"/><text x="68" y="130" text-anchor="middle" font-size="10">g2</text>
    <rect x="100" y="20" width="36" height="100" fill="#22c55e"/><text x="118" y="130" text-anchor="middle" font-size="10">g3</text>
    <rect x="150" y="90" width="36" height="30" fill="#dcfce7"/><text x="168" y="130" text-anchor="middle" font-size="10">g4</text>
    <line x1="-10" y1="70" x2="200" y2="70" stroke="#b45309" stroke-dasharray="4 2"/>
    <text x="205" y="74" font-size="10" fill="#b45309">mean</text>
  </g>
  <text x="280" y="130" font-size="22" fill="#1c1917">→</text>
  <!-- advantage bars -->
  <text x="480" y="55" text-anchor="middle" font-size="11" fill="#78716c">Advantages Â_g</text>
  <g transform="translate(360,70)">
    <line x1="-10" y1="70" x2="280" y2="70" stroke="#78716c" stroke-width="1"/>
    <rect x="20" y="40" width="40" height="30" fill="#3b82f6"/><text x="40" y="150" text-anchor="middle" font-size="10">+</text>
    <rect x="80" y="70" width="40" height="25" fill="#f87171"/><text x="100" y="150" text-anchor="middle" font-size="10">−</text>
    <rect x="140" y="10" width="40" height="60" fill="#1d4ed8"/><text x="160" y="150" text-anchor="middle" font-size="10">++</text>
    <rect x="200" y="70" width="40" height="40" fill="#ef4444"/><text x="220" y="150" text-anchor="middle" font-size="10">−−</text>
    <text x="130" y="180" text-anchor="middle" font-size="11" fill="#57534e">Â = (R − mean) / (std + ε)   ·   no critic V(s)</text>
  </g>
</svg>'''


def svg_clip_ratio() -> str:
    return '''<svg viewBox="0 0 720 240" xmlns="http://www.w3.org/2000/svg" class="viz-svg" role="img" aria-label="PPO clip">
  <rect width="720" height="240" fill="#faf8f5"/>
  <text x="360" y="28" text-anchor="middle" font-size="13" font-family="Georgia,serif" fill="#1c1917">Clipped surrogate: trust region on importance ratio r</text>
  <!-- axes -->
  <line x1="80" y1="180" x2="640" y2="180" stroke="#a8a29e"/>
  <line x1="80" y1="50" x2="80" y2="180" stroke="#a8a29e"/>
  <text x="650" y="185" font-size="11" fill="#57534e">r</text>
  <text x="60" y="55" font-size="11" fill="#57534e">obj</text>
  <!-- unclipped line for A>0 -->
  <line x1="80" y1="160" x2="520" y2="60" stroke="#94a3b8" stroke-dasharray="4 3" stroke-width="1.5"/>
  <text x="530" y="58" font-size="10" fill="#64748b">r·Â (Â&gt;0)</text>
  <!-- clipped plateau -->
  <polyline points="80,160 200,130 360,90 360,90 520,90" stroke="#1d4ed8" stroke-width="2.5" fill="none"/>
  <line x1="200" y1="50" x2="200" y2="180" stroke="#b45309" stroke-dasharray="3 2"/>
  <line x1="360" y1="50" x2="360" y2="180" stroke="#b45309" stroke-dasharray="3 2"/>
  <text x="200" y="200" text-anchor="middle" font-size="11" fill="#b45309">1−ε</text>
  <text x="360" y="200" text-anchor="middle" font-size="11" fill="#b45309">1+ε</text>
  <text x="280" y="80" text-anchor="middle" font-size="11" fill="#1d4ed8">clip binds → no huge updates</text>
  <text x="360" y="228" text-anchor="middle" font-size="11" fill="#57534e">ε = clip_eps (0.2 → 0.05 across phases)</text>
</svg>'''


def svg_mdp_waypoints() -> str:
    return '''<svg viewBox="0 0 720 200" xmlns="http://www.w3.org/2000/svg" class="viz-svg" role="img" aria-label="Waypoint MDP">
  <rect width="720" height="200" fill="#faf8f5"/>
  <rect x="30" y="50" width="150" height="100" rx="8" fill="#1c1917"/>
  <text x="105" y="90" text-anchor="middle" font-size="12" fill="#a8a29e">STATE s</text>
  <text x="105" y="112" text-anchor="middle" font-size="11" fill="#fafaf9">frozen BEV</text>
  <text x="105" y="130" text-anchor="middle" font-size="11" fill="#fafaf9">+ queries</text>
  <text x="200" y="105" font-size="20" fill="#1c1917">→</text>
  <rect x="230" y="50" width="170" height="100" rx="8" fill="#fff7ed" stroke="#c2410c" stroke-width="1.5"/>
  <text x="315" y="85" text-anchor="middle" font-size="12" fill="#c2410c">ACTION a</text>
  <text x="315" y="108" text-anchor="middle" font-size="11" fill="#9a3412">Δ₁…Δ₆ ~ N(μ,σ²)</text>
  <text x="315" y="128" text-anchor="middle" font-size="11" fill="#9a3412">τ = cumsum(Δ)</text>
  <text x="420" y="105" font-size="20" fill="#1c1917">→</text>
  <rect x="450" y="50" width="240" height="100" rx="8" fill="#ecfdf5" stroke="#047857" stroke-width="1.5"/>
  <text x="570" y="85" text-anchor="middle" font-size="12" fill="#047857">REWARD R(s,a)</text>
  <text x="570" y="110" text-anchor="middle" font-size="11" fill="#065f46">−w·ADE −w·FDE</text>
  <text x="570" y="130" text-anchor="middle" font-size="11" fill="#065f46">−w·col −w·comfort</text>
</svg>'''


def svg_policy_tensor_anatomy() -> str:
    """Show how a [6,2] increment tensor becomes a trajectory and a group."""
    steps = []
    path_points = []
    x, y = 76, 258
    deltas = ((22, -10), (25, -15), (29, -18), (33, -17), (37, -12), (40, -5))
    for idx, (dx, dy) in enumerate(deltas):
        nx, ny = x + dx, y + dy
        path_points.append(f'{nx},{ny}')
        steps.append(
            f'<g><rect x="{54 + idx * 76}" y="62" width="58" height="44" rx="2" '
            f'fill="#fffdf9" stroke="#d7cfc5"/><text x="{83 + idx * 76}" y="79" '
            f'text-anchor="middle" class="sv-kicker">t={idx + 1}</text><text x="{83 + idx * 76}" '
            f'y="96" text-anchor="middle" class="sv-mono">Δx, Δy</text></g>'
        )
        x, y = nx, ny
    samples = ''.join(
        f'<path d="M548 249 C588 {225 + offset}, 627 {183 + offset}, 680 {137 + offset}" '
        f'fill="none" stroke="#7c3aed" stroke-width="1.6" stroke-dasharray="4 4" opacity="{opacity}"/>'
        for offset, opacity in ((-18, '.35'), (-8, '.52'), (7, '.68'), (18, '.4'))
    )
    return f'''<svg viewBox="0 0 760 340" xmlns="http://www.w3.org/2000/svg" class="viz-svg concept-svg"
  role="img" aria-label="A six by two increment tensor accumulates into a waypoint path and branches into G samples">
  <rect width="760" height="340" fill="#fbf8f3"/>
  <text x="42" y="29" class="sv-kicker">THE ACTION HAS A SHAPE</text>
  <text x="42" y="49" class="sv-title">Six local motions become one global future</text>
  {''.join(steps)}
  <path d="M515 84 H566" stroke="#8b8177" marker-end="url(#tensor-arrow)"/>
  <defs><marker id="tensor-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#8b8177"/></marker></defs>
  <rect x="580" y="55" width="132" height="58" rx="2" fill="#e6f3f0" stroke="#0f6b5c"/>
  <text x="646" y="78" text-anchor="middle" class="sv-kicker" fill="#0f6b5c">POLICY OUTPUT</text>
  <text x="646" y="99" text-anchor="middle" class="sv-math">μ, σ ∈ ℝ⁶ˣ²</text>
  <line x1="42" y1="136" x2="718" y2="136" stroke="#e4ddd3"/>
  <text x="42" y="163" class="sv-kicker">CUMSUM IS THE GEOMETRY BRIDGE</text>
  <path d="M76 258 L{' L'.join(path_points)}" fill="none" stroke="#2563eb" stroke-width="3"/>
  <circle cx="76" cy="258" r="5" fill="#1a1714"/>
  {''.join(f'<circle cx="{point.split(",")[0]}" cy="{point.split(",")[1]}" r="3" fill="#2563eb"/>' for point in path_points)}
  <text x="76" y="280" text-anchor="middle" class="sv-note">ego</text>
  <text x="292" y="193" class="sv-math" fill="#2563eb">τ = cumsum(Δ)</text>
  <path d="M462 236 H520" stroke="#8b8177" marker-end="url(#tensor-arrow)"/>
  {samples}
  <path d="M548 249 C588 217,627 177,680 131" fill="none" stroke="#2563eb" stroke-width="3"/>
  <text x="614" y="286" text-anchor="middle" class="sv-note">one state, G complete paths</text>
  <g transform="translate(520 304)"><circle r="3" fill="#2563eb"/><text x="9" y="4" class="sv-note">μ deploys</text>
  <circle cx="94" r="3" fill="#7c3aed"/><text x="103" y="4" class="sv-note">samples train</text></g>
</svg>'''


def svg_reward_geometry() -> str:
    """Turn reward terms into visible geometric measurements on one path."""
    return '''<svg viewBox="0 0 760 390" xmlns="http://www.w3.org/2000/svg" class="viz-svg concept-svg"
  role="img" aria-label="ADE, FDE, collision, and comfort penalties measured on a waypoint trajectory">
  <defs><marker id="reward-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7Z" fill="#c45c26"/></marker></defs>
  <rect width="760" height="390" fill="#fbf8f3"/>
  <text x="42" y="30" class="sv-kicker">REWARD IS NOT AN ABSTRACT SCORE</text>
  <text x="42" y="51" class="sv-title">It is four rulers laid over the same future</text>
  <g transform="translate(42 82)">
    <path d="M0 246 H430 M0 246 V0" stroke="#d7cfc5"/>
    <path d="M20 224 C80 205 132 176 181 142 S286 83 398 42" fill="none" stroke="#0f6b5c" stroke-width="3"/>
    <path d="M20 224 C78 217 132 189 187 164 S299 134 398 104" fill="none" stroke="#7c3aed" stroke-width="2.5"/>
    <g stroke="#c45c26" stroke-width="1.4" stroke-dasharray="3 3">
      <path d="M78 205 L78 217"/><path d="M132 176 L132 189"/><path d="M187 138 L187 164"/>
      <path d="M242 108 L242 146"/><path d="M299 78 L299 134"/><path d="M398 42 L398 104"/>
    </g>
    <path d="M410 44 H453 M410 104 H453" stroke="#c45c26"/><path d="M446 47 V101" stroke="#c45c26" marker-end="url(#reward-arrow)"/>
    <text x="459" y="77" class="sv-label" fill="#c45c26">FDE</text>
    <text x="222" y="205" class="sv-label" fill="#c45c26">ADE = mean of six gaps</text>
    <rect x="255" y="99" width="54" height="58" fill="#c45c26" opacity=".1" stroke="#c45c26" stroke-dasharray="4 3"/>
    <text x="282" y="126" text-anchor="middle" class="sv-kicker" fill="#c45c26">OCC</text>
    <text x="282" y="142" text-anchor="middle" class="sv-note">collision</text>
    <circle cx="20" cy="224" r="4" fill="#1a1714"/>
    <text x="20" y="240" text-anchor="middle" class="sv-note">ego</text>
    <text x="335" y="34" class="sv-note" fill="#0f6b5c">expert τ★</text>
    <text x="329" y="122" class="sv-note" fill="#7c3aed">sample τ(g)</text>
  </g>
  <g transform="translate(548 92)">
    <text x="0" y="0" class="sv-kicker">COMFORT RULER</text>
    <text x="0" y="21" class="sv-note">second difference of Δ</text>
    <path d="M0 78 L34 52 L68 74 L102 28 L136 66" fill="none" stroke="#c45c26" stroke-width="2"/>
    <g fill="#c45c26"><circle cx="0" cy="78" r="3"/><circle cx="34" cy="52" r="3"/><circle cx="68" cy="74" r="3"/><circle cx="102" cy="28" r="3"/><circle cx="136" cy="66" r="3"/></g>
    <text x="68" y="101" text-anchor="middle" class="sv-note">zig-zag → larger jerk</text>
    <line x1="0" y1="128" x2="150" y2="128" stroke="#e4ddd3"/>
    <text x="0" y="157" class="sv-math">R = − Σ w · penalty</text>
    <text x="0" y="185" class="sv-note">less error, collision and jerk</text>
    <text x="0" y="201" class="sv-note">means a larger reward</text>
  </g>
</svg>'''


def svg_reference_kl() -> str:
    return '''<svg viewBox="0 0 760 290" xmlns="http://www.w3.org/2000/svg" class="viz-svg concept-svg"
  role="img" aria-label="Reference, behavior, and current policy distributions">
  <rect width="760" height="290" fill="#fbf8f3"/>
  <text x="42" y="30" class="sv-kicker">THREE POLICIES, THREE JOBS</text>
  <text x="42" y="51" class="sv-title">The reference anchors; the behavior samples; the current policy learns</text>
  <line x1="58" y1="224" x2="704" y2="224" stroke="#bfb6ac"/>
  <path d="M92 224 C150 224 156 95 240 95 S330 224 386 224" fill="none" stroke="#8b8177" stroke-width="2" stroke-dasharray="5 4"/>
  <path d="M151 224 C213 224 220 75 309 75 S408 224 470 224" fill="none" stroke="#7c3aed" stroke-width="2.5"/>
  <path d="M214 224 C271 224 282 108 361 108 S448 224 512 224" fill="none" stroke="#0f6b5c" stroke-width="3"/>
  <line x1="240" y1="91" x2="240" y2="224" stroke="#8b8177" opacity=".25"/>
  <line x1="309" y1="71" x2="309" y2="224" stroke="#7c3aed" opacity=".25"/>
  <line x1="361" y1="104" x2="361" y2="224" stroke="#0f6b5c" opacity=".25"/>
  <text x="121" y="88" class="sv-label" fill="#8b8177">πref · LoRA off</text>
  <text x="286" y="62" class="sv-label" fill="#7c3aed">πold · makes actions</text>
  <text x="381" y="104" class="sv-label" fill="#0f6b5c">πθ · receives gradients</text>
  <path d="M240 251 H361" stroke="#c45c26" stroke-width="2"/>
  <path d="M240 246 V256 M361 246 V256" stroke="#c45c26" stroke-width="2"/>
  <text x="300" y="274" text-anchor="middle" class="sv-note" fill="#c45c26">KL resists drift from SFT</text>
  <g transform="translate(548 92)">
    <rect width="155" height="98" rx="2" fill="#fffdf9" stroke="#e4ddd3"/>
    <text x="14" y="22" class="sv-kicker">STRICT PPO NEEDS</text>
    <text x="14" y="45" class="sv-mono">sample with πold</text>
    <text x="14" y="63" class="sv-mono">update πθ later</text>
    <text x="14" y="84" class="sv-note" fill="#c45c26">same pass ⇒ ratio = 1</text>
  </g>
</svg>'''


def svg_total_loss_gradient() -> str:
    return '''<svg viewBox="0 0 760 330" xmlns="http://www.w3.org/2000/svg" class="viz-svg concept-svg"
  role="img" aria-label="Three loss signals flow only into LoRA matrices and log standard deviation">
  <defs><marker id="grad-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#746c65"/></marker></defs>
  <rect width="760" height="330" fill="#fbf8f3"/>
  <text x="42" y="30" class="sv-kicker">THE COMPLETE LEARNING CIRCUIT</text>
  <text x="42" y="51" class="sv-title">Three signals meet, but gradients have only two destinations</text>
  <g transform="translate(42 86)">
    <rect width="168" height="54" rx="2" fill="#efe9ff" stroke="#7c3aed"/><text x="14" y="23" class="sv-kicker" fill="#7c3aed">RELATIVE PREFERENCE</text><text x="14" y="42" class="sv-math">LGRPO</text>
    <rect y="73" width="168" height="54" rx="2" fill="#e6f3f0" stroke="#0f6b5c"/><text x="14" y="96" class="sv-kicker" fill="#0f6b5c">REFERENCE ANCHOR</text><text x="14" y="115" class="sv-math">β LKL</text>
    <rect y="146" width="168" height="54" rx="2" fill="#f9e8de" stroke="#c45c26"/><text x="14" y="169" class="sv-kicker" fill="#c45c26">MEAN-PATH PULL</text><text x="14" y="188" class="sv-math">λ ADE(μ)</text>
    <path d="M168 27 H244 M168 100 H244 M168 173 H244" stroke="#746c65" marker-end="url(#grad-arrow)"/>
    <circle cx="270" cy="100" r="45" fill="#fffdf9" stroke="#1a1714" stroke-width="1.5"/>
    <text x="270" y="94" text-anchor="middle" class="sv-kicker">TOTAL</text><text x="270" y="116" text-anchor="middle" class="sv-math">L</text>
    <path d="M315 100 H384" stroke="#746c65" marker-end="url(#grad-arrow)"/>
    <path d="M410 100 C444 100 448 49 481 49 M410 100 C444 100 448 151 481 151" fill="none" stroke="#746c65" marker-end="url(#grad-arrow)"/>
    <rect x="490" y="18" width="172" height="62" rx="2" fill="#e6f3f0" stroke="#0f6b5c"/><text x="576" y="43" text-anchor="middle" class="sv-kicker" fill="#0f6b5c">TRAINABLE</text><text x="576" y="64" text-anchor="middle" class="sv-math">LoRA A, B</text>
    <rect x="490" y="120" width="172" height="62" rx="2" fill="#efe9ff" stroke="#7c3aed"/><text x="576" y="145" text-anchor="middle" class="sv-kicker" fill="#7c3aed">TRAINABLE</text><text x="576" y="166" text-anchor="middle" class="sv-math">log σ</text>
    <path d="M315 130 C360 199 405 215 490 215" fill="none" stroke="#b8afa5" stroke-dasharray="4 4"/>
    <rect x="490" y="198" width="172" height="42" rx="2" fill="#eeeae3" stroke="#b8afa5"/><text x="576" y="224" text-anchor="middle" class="sv-label" fill="#746c65">frozen UniAD · no gradient</text>
    <path d="M563 202 l26 34 M589 202 l-26 34" stroke="#c45c26" stroke-width="2"/>
  </g>
</svg>'''
