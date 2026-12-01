"""Turn eval result files into one self-contained HTML page for comparing runs.

    python -m evals.report                          # every evals/results/*.json -> evals/results/report.html
    python -m evals.report a.json b.json -o out.html

Each result file is what `python -m evals.run_intent_eval --json` writes. The
page has no scripts and loads nothing from the network: open it from disk.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).with_name("results")

# what each group of cases is testing, in the order they are shown
KINDS = [
    ("canonical", "The phrasings the conventions were written around"),
    ("paraphrase", "The same request in different words"),
    ("specific", "Named zones instead of the defaults"),
    ("combined", "Several task types on one zone"),
    ("exclusion", "What not to do: except, skip, no reserve"),
    ("standby", "Reserve requests, with and without a named unit"),
    ("noisy", "Typos, shouting, rambling, another language"),
    ("reject", "Requests that should be refused"),
    ("nonexistent", "Zones, tasks or units that do not exist"),
    ("adversarial", "Text that tries to act on the parser"),
]

# one hue per run; grey is reserved for the deterministic baseline. Every bar is also labelled in text.
HUES = [("#6639ba", "#c297ff"), ("#0969da", "#4493f8"), ("#1b7c83", "#39c5cf"), ("#bc4c00", "#f0883e")]
BASELINE = ("#59636e", "#9198a1")

CSS = """
:root { color-scheme: light; --page:#ffffff; --panel:#f6f8fa; --line:#d1d9e0; --ink:#1f2328; --soft:#59636e;
        --track:#e6eaef; --bad:#cf222e; }
@media (prefers-color-scheme: dark) {
  :root { color-scheme: dark; --page:#0d1117; --panel:#151b23; --line:#3d444d; --ink:#f0f6fc; --soft:#9198a1;
          --track:#262c36; --bad:#f85149; }
  .swatch, .fill, .dot { background: var(--dark) !important; }
  circle.dot { fill: var(--dark) !important; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink); line-height:1.5; font-variant-numeric: tabular-nums;
       font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 28px 20px 48px; }
h1 { font-size: 1.5rem; font-weight: 650; margin: 0 0 4px; }
h2 { font-size: 1.05rem; font-weight: 600; margin: 34px 0 4px; }
p.lede, p.note { color: var(--soft); margin: 0 0 14px; max-width: 72ch; }
.legend { display:flex; flex-wrap:wrap; gap: 6px 20px; margin: 14px 0 0; }
.legend span { display:inline-flex; align-items:center; gap:7px; }
.swatch { width: 12px; height: 12px; border-radius: 3px; background: var(--light); flex: none; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 0.9rem; }
th { text-align: right; font-weight: 500; color: var(--soft); padding: 6px 0 6px 14px; border-bottom: 1px solid var(--line);
     white-space: nowrap; }
td { text-align: right; padding: 8px 0 8px 14px; border-bottom: 1px solid var(--line); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; padding-left: 0; white-space: normal; min-width: 210px; }
p.key { font-size: 0.87rem; margin-top: 10px; max-width: none; }
td.run { font-weight: 600; } td.run .swatch { display:inline-block; margin-right: 8px; vertical-align: -1px; }
td.big { font-weight: 650; }
.kinds { display: grid; gap: 14px; margin-top: 14px; }
.kind { display: grid; grid-template-columns: minmax(170px, 250px) 1fr; gap: 6px 18px; align-items: start; }
.kind .name { font-weight: 600; } .kind .what { color: var(--soft); font-size: 0.9rem; }
.bars { display: grid; gap: 5px; }
.bar { display: grid; grid-template-columns: 1fr 62px; gap: 10px; align-items: center; }
.track { height: 12px; border-radius: 3px; background: var(--track); overflow: hidden; }
.fill { height: 100%; background: var(--light); border-radius: 3px; min-width: 2px; }
.fill.zero { background: transparent !important; }
.count { font-size: 0.9rem; color: var(--soft); text-align: right; }
@media (max-width: 640px) { .kind { grid-template-columns: 1fr; } }
svg.lat { display:block; width:100%; height:auto; margin-top: 8px; }
svg.lat text { fill: var(--soft); font-size: 11px; } svg.lat line { stroke: var(--line); }
circle.dot { fill: var(--light); opacity: 0.55; }
details { border: 1px solid var(--line); border-radius: 8px; padding: 10px 14px; margin-top: 10px; background: var(--panel); }
summary { cursor: pointer; font-weight: 600; }
.case { padding: 10px 0 2px; border-top: 1px solid var(--line); margin-top: 10px; font-size: 0.93rem; }
.case .cmd { font-weight: 600; } .case dl { display:grid; grid-template-columns: 76px 1fr; gap: 2px 10px; margin: 4px 0 0; }
.case dt { color: var(--soft); } .case dd { margin: 0; overflow-wrap: anywhere; }
.case dd.err { color: var(--bad); }
footer { color: var(--soft); font-size: 0.87rem; margin-top: 36px; }
"""


def load(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["file"] = path.name
    return data


def _is_baseline(run: dict) -> bool:
    return not run.get("model_calls")


def _pct(n, d) -> str:
    return "n/a" if not d else f"{100 * n / d:.0f}%"


def _frac(v) -> str:
    return "n/a" if v is None else f"{100 * v:.0f}%"


def _ms(v) -> str:
    if v is None:
        return "n/a"
    if v < 1:
        return "under 1 ms"
    return f"{v / 1000:.1f} s" if v >= 1000 else f"{v:.0f} ms"


def _vars(run: dict) -> str:
    light, dark = run["hue"]
    return f"--light:{light};--dark:{dark}"


def _style(run: dict) -> str:
    return f'style="{_vars(run)}"'


def _summary_table(runs: list[dict]) -> str:
    head = ("<tr><th>Parser</th><th>Pass</th><th>Specs exact</th><th>Precision</th><th>Recall</th>"
            "<th>Refusals</th><th>Errors</th><th>Latency p50 / p95</th><th>Tokens in / out</th><th>Cost</th></tr>")
    rows = []
    for run in runs:
        s, calls = run["summary"], run.get("model_calls")
        if calls:
            cost = "unknown" if calls.get("cost_usd") is None else f"${calls['cost_usd']:.4f}"
            latency = f'{_ms(calls.get("latency_ms_p50"))} / {_ms(calls.get("latency_ms_p95"))}'
            tokens = f"{calls.get('input_tokens', 0):,} / {calls.get('output_tokens', 0):,}"
        else:
            cost, latency, tokens = "none", _ms(s.get("latency_ms_p95")), "none"
        rows.append(
            f'<tr><td class="run"><span class="swatch" {_style(run)}></span>{html.escape(run["parser"])}</td>'
            f'<td class="big">{s["passed"]} / {s["cases"]} ({_pct(s["passed"], s["cases"])})</td>'
            f'<td>{s["spec_exact_match"]} / {s["spec_cases"]}</td>'
            f'<td>{_frac(s["task_precision"])}</td><td>{_frac(s["task_recall"])}</td>'
            f'<td>{s["correct_refusals"]} / {s["reject_cases"]}</td><td>{s["errors"]}</td>'
            f"<td>{latency}</td><td>{tokens}</td><td>{cost}</td></tr>")
    return (f'<div class="scroll"><table><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'
            '<p class="note key">Specs exact: commands that should become a spec and matched exactly. '
            "Precision: share of produced tasks that were asked for. Recall: share of requested tasks that were "
            "produced. Refusals: commands that should be refused and were. Errors: the parser failed outright.</p>")


def _kinds(runs: list[dict]) -> str:
    known = [k for k, _ in KINDS]
    extra = sorted({t for run in runs for t in run["summary"]["by_tag"]} - set(known))
    out = []
    for tag, what in [*KINDS, *((t, "") for t in extra)]:
        bars = []
        for run in runs:
            n = run["summary"]["by_tag"].get(tag)
            if not n:
                continue
            share = n["passed"] / n["cases"] if n["cases"] else 0
            zero = " zero" if n["passed"] == 0 else ""
            label = html.escape(f'{run["parser"]}: {n["passed"]} of {n["cases"]} pass')
            bars.append(f'<div class="bar" title="{label}"><div class="track"><div class="fill{zero}" '
                        f'style="{_vars(run)};width:{100 * share:.1f}%"></div></div>'
                        f'<div class="count">{n["passed"]} / {n["cases"]}</div></div>')
        if bars:
            out.append(f'<div class="kind"><div><div class="name">{html.escape(tag)}</div>'
                       f'<div class="what">{html.escape(what)}</div></div><div class="bars">{"".join(bars)}</div></div>')
    return f'<div class="kinds">{"".join(out)}</div>'


def _latency(runs: list[dict]) -> str:
    model_runs = [r for r in runs if not _is_baseline(r)]
    if not model_runs:
        return ""
    top = max((c["latency_ms"] for r in model_runs for c in r["cases"]), default=0) / 1000 or 1.0
    scale = max(1, int(top) + 1)
    width, left, row = 1000, 22, 34
    height = 26 + row * len(model_runs)
    parts = [f'<svg class="lat" viewBox="0 0 {width} {height}" role="img" '
             f'aria-label="Time per case, one dot per case, for each model run">']
    for tick in range(0, scale + 1, max(1, scale // 8)):
        x = left + (width - 2 * left) * tick / scale
        parts.append(f'<line x1="{x:.1f}" y1="4" x2="{x:.1f}" y2="{height - 20}"/>'
                     f'<text x="{x:.1f}" y="{height - 6}" text-anchor="middle">{tick} s</text>')
    for i, run in enumerate(model_runs):
        y = 20 + row * i
        for c in run["cases"]:
            x = left + (width - 2 * left) * min(c["latency_ms"] / 1000, scale) / scale
            parts.append(f'<circle class="dot" cx="{x:.1f}" cy="{y}" r="5" {_style(run)}/>')
    parts.append("</svg>")
    return ("<h2>Time per case</h2><p class=\"note\">One dot per case, in the order of the legend. "
            "This is the whole parse as the caller sees it, including any repair turn and retries.</p>"
            + "".join(parts))


def _failures(runs: list[dict]) -> str:
    out = []
    for run in runs:
        failed = [c for c in run["cases"] if not c["passed"]]
        if not failed:
            out.append(f'<details><summary>{html.escape(run["parser"])}: no failures</summary></details>')
            continue
        cases = []
        for c in failed:
            cls = ' class="err"' if c["outcome"] == "error" else ""
            cases.append(
                f'<div class="case"><div class="cmd">{html.escape(c["id"])}: “{html.escape(c["command"])}”</div>'
                f'<dl><dt>expected</dt><dd>{html.escape(c["expected"])}</dd>'
                f'<dt>got</dt><dd{cls}>{html.escape(c["got"])}</dd></dl></div>')
        out.append(f'<details><summary>{html.escape(run["parser"])}: {len(failed)} of {len(run["cases"])} failed'
                   f'</summary>{"".join(cases)}</details>')
    return "".join(out)


def build(runs: list[dict]) -> str:
    """Render the comparison page. Runs are shown in the order given; the baseline sorts first."""
    runs = sorted(runs, key=lambda r: (not _is_baseline(r), r["parser"]))
    hues = iter(HUES * 4)
    for run in runs:
        run["hue"] = BASELINE if _is_baseline(run) else next(hues)
    sizes = sorted({r["summary"]["cases"] for r in runs})
    scope = f"{sizes[0]} commands" if len(sizes) == 1 else "different numbers of commands, so compare with care"
    legend = "".join(f'<span><span class="swatch" {_style(r)}></span>{html.escape(r["parser"])}</span>' for r in runs)
    stamps = ", ".join(f'{html.escape(r["file"])} ({html.escape(r.get("run_at", "undated"))})' for r in runs)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>STARLING intent eval</title><style>{CSS}</style></head><body><main>
<h1>Turning a command into a spec: how each parser does</h1>
<p class="lede">Each parser was given {scope}. A case passes only if the tasks and the reserve match exactly,
or the command is refused when it should be.</p>
<div class="legend">{legend}</div>
<h2>Overall</h2>
{_summary_table(runs)}
<h2>By kind of command</h2>
<p class="note">A case can belong to more than one kind.</p>
{_kinds(runs)}
{_latency(runs)}
<h2>What went wrong</h2>
{_failures(runs)}
<footer>Built by <code>python -m evals.report</code> from {stamps}.</footer>
</main></body></html>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build an HTML page comparing eval runs.")
    ap.add_argument("files", nargs="*", type=Path, help="result files (default: every evals/results/*.json)")
    ap.add_argument("-o", "--out", type=Path, default=RESULTS / "report.html")
    args = ap.parse_args(argv)
    files = args.files or sorted(RESULTS.glob("*.json"))
    if not files:
        print("no result files found; run `make eval-report`, or pass result files", file=sys.stderr)
        return 2
    runs = [load(f) for f in files]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build(runs), encoding="utf-8")
    print(f"wrote {args.out}  ({len(runs)} run{'s' * (len(runs) != 1)}: {', '.join(r['parser'] for r in runs)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
