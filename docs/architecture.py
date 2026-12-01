"""Builds docs/architecture-light.svg and docs/architecture-dark.svg.

    python docs/architecture.py

Two files because a GitHub README picks an image per theme with <picture>.
Colour carries one meaning: who decides. Violet is the single step a language
model touches, amber is a person, and everything else is deterministic code.
"""
from __future__ import annotations

from pathlib import Path

W, H = 960, 436
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace"

THEMES = {
    "light": {"ink": "#1f2328", "soft": "#59636e", "line": "#afb8c1", "fill": "#f6f8fa",
              "model": "#6639ba", "model_fill": "#f3eefc", "human": "#9a6700", "human_fill": "#fff8c5"},
    "dark": {"ink": "#f0f6fc", "soft": "#9198a1", "line": "#545d68", "fill": "#151b23",
             "model": "#c297ff", "model_fill": "#211a33", "human": "#e3b341", "human_fill": "#2e2511"},
}

NODE_W, NODE_H, TOP, LOW = 168, 108, 14, 232
DROP = 50   # x offset, inside a node, of the arrows that leave it downwards towards the person
COLS = [12 + i * (NODE_W + 24) for i in range(5)]   # x of each column


def node(x, y, title, lines, files, kind="code", w=NODE_W, h=NODE_H):
    stroke = {"code": "var(--line)", "model": "var(--model)", "human": "var(--human)"}[kind]
    fill = {"code": "var(--fill)", "model": "var(--model-fill)", "human": "var(--human-fill)"}[kind]
    head = {"code": "var(--ink)", "model": "var(--model)", "human": "var(--human)"}[kind]
    width = "1.6" if kind != "code" else "1.1"
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>',
           f'<text x="{x + 13}" y="{y + 25}" class="title" fill="{head}">{title}</text>']
    for i, line in enumerate(lines):
        out.append(f'<text x="{x + 13}" y="{y + 46 + i * 17}" class="body">{line}</text>')
    if files:
        out.append(f'<text x="{x + 13}" y="{y + h - 11}" class="file">{files}</text>')
    return "\n".join(out)


def arrow(d, label=None, lx=0, ly=0, anchor="start", colour="var(--soft)", dashed=False):
    dash = ' stroke-dasharray="4 4"' if dashed else ""
    marker = "tip-human" if colour == "var(--human)" else "tip"
    out = f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="1.4"{dash} marker-end="url(#{marker})"/>'
    if label:
        out += f'\n<text x="{lx}" y="{ly}" class="edge" text-anchor="{anchor}" fill="{colour}">{label}</text>'
    return out


def build(theme: str) -> str:
    c = THEMES[theme]
    mid = TOP + NODE_H // 2
    human_x, human_w = COLS[1], COLS[2] + 2 * DROP - COLS[1]
    gap_mid = (human_x + human_w + COLS[3]) / 2   # middle of the space between the person and Recovery
    between = (TOP + NODE_H + LOW) / 2 + 4        # text baseline halfway between the two rows
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-labelledby="t d" font-family="{FONT}">',
        '<title id="t">STARLING architecture</title>',
        '<desc id="d">A command goes to a language model, which produces a typed spec or refuses. The spec is '
        'validated, a deterministic CBBA auction allocates the work, and simulated units execute it. When a unit '
        'stops sending heartbeats, a failure detector triggers a re-auction among the survivors. A refused command, '
        'a rejected spec, or work that no surviving unit can do goes to a person.</desc>',
        "<style>",
        f"  svg {{ --ink:{c['ink']}; --soft:{c['soft']}; --line:{c['line']}; --fill:{c['fill']};",
        f"        --model:{c['model']}; --model-fill:{c['model_fill']}; --human:{c['human']}; --human-fill:{c['human_fill']}; }}",
        "  .title { font-size: 14.5px; font-weight: 600; }",
        "  .body  { font-size: 13px; fill: var(--ink); }",
        f"  .file  {{ font-size: 11px; fill: var(--soft); font-family: {MONO}; }}",
        "  .edge  { font-size: 12px; }",
        "  .key   { font-size: 12.5px; fill: var(--ink); }",
        "</style>",
        "<defs>",
        '<marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0 0 L10 5 L0 10 z" fill="var(--soft)"/></marker>',
        '<marker id="tip-human" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0 0 L10 5 L0 10 z" fill="var(--human)"/></marker>',
        "</defs>",

        # top row: the path of a command
        node(COLS[0], TOP, "Command", ["“Sweep the blocks,", "thermal on the", "collapse, keep one", "in reserve.”"], ""),
        node(COLS[1], TOP, "Language model", ["Writes a spec via a", "strict tool call, or", "refuses."],
             "intent.py", "model"),
        node(COLS[2], TOP, "Typed spec", ["Validated. Anything", "that does not exist", "is rejected."], "spec.py"),
        node(COLS[3], TOP, "CBBA auction", ["Units bid on tasks", "they can do. No unit", "is named in code."],
             "planner.py  cbba.py"),
        node(COLS[4], TOP, "Fleet (simulated)", ["Units run their", "queues and heartbeat", "over gRPC."],
             "agent/  world.py"),
    ]
    for a, b in zip(COLS, COLS[1:], strict=False):
        parts.append(arrow(f"M{a + NODE_W + 2} {mid} H{b - 3}"))

    parts += [
        # bottom row: failure loop, and the place every stop leads to
        node(COLS[4], LOW, "Failure detector", ["φ-accrual suspicion", "on each unit’s", "heartbeat history."],
             "phi_accrual.py"),
        node(COLS[3], LOW, "Recovery", ["Survivors keep work", "in progress. The", "rest is re-bid."],
             "planner.py  policy.py"),
        node(human_x, LOW, "A person decides", ["The system stops and says why.", "It does not guess, and it does",
                                                "not quietly drop the work."],
             "", "human", w=human_w),

        arrow(f"M{COLS[4] + NODE_W / 2} {TOP + NODE_H + 2} V{LOW - 3}", "heartbeats stop",
              COLS[4] + NODE_W / 2 - 9, between, anchor="end", dashed=True),
        arrow(f"M{COLS[4] - 2} {LOW + NODE_H / 2} H{COLS[3] + NODE_W + 3}"),
        arrow(f"M{COLS[3] + NODE_W / 2} {LOW - 2} V{TOP + NODE_H + 3}", "re-auction",
              COLS[3] + NODE_W / 2 - 9, between, anchor="end"),
        arrow(f"M{COLS[3] - 2} {LOW + NODE_H / 2} H{human_x + human_w + 3}", "no capable",
              gap_mid, LOW + NODE_H / 2 - 9, anchor="middle", colour="var(--human)"),
        f'<text x="{gap_mid}" y="{LOW + NODE_H / 2 + 18}" class="edge" text-anchor="middle" '
        'fill="var(--human)">unit left</text>',
        arrow(f"M{COLS[1] + DROP} {TOP + NODE_H + 2} V{LOW - 3}", "refuses the command",
              COLS[1] + DROP + 9, between, colour="var(--human)"),
        arrow(f"M{COLS[2] + DROP} {TOP + NODE_H + 2} V{LOW - 3}", "rejects the spec",
              COLS[2] + DROP + 9, between, colour="var(--human)"),

        # key: what the three colours mean
        f'<rect x="{COLS[0]}" y="{H - 52}" width="13" height="13" rx="3" fill="var(--model-fill)" stroke="var(--model)" stroke-width="1.6"/>',
        f'<text x="{COLS[0] + 21}" y="{H - 41}" class="key">The only step a model touches. Every call is logged '
        'with latency, tokens and cost, and scored against 50 golden cases.</text>',
        f'<rect x="{COLS[0]}" y="{H - 28}" width="13" height="13" rx="3" fill="var(--fill)" stroke="var(--line)" stroke-width="1.1"/>',
        f'<text x="{COLS[0] + 21}" y="{H - 17}" class="key">Deterministic code: the same input gives the same plan.</text>',
        f'<rect x="{COLS[3]}" y="{H - 28}" width="13" height="13" rx="3" fill="var(--human-fill)" stroke="var(--human)" stroke-width="1.6"/>',
        f'<text x="{COLS[3] + 21}" y="{H - 17}" class="key">Handed to a person, with the reason.</text>',
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    here = Path(__file__).parent
    for theme in THEMES:
        (here / f"architecture-{theme}.svg").write_text(build(theme), encoding="utf-8")
        print("wrote", f"docs/architecture-{theme}.svg")
