"""Eval harness for the intent -> spec step.

Runs every case in evals/intent_cases.jsonl through a parser and scores the
result against the expected spec (or the expected refusal).

    python -m evals.run_intent_eval                 # rules parser: no key, deterministic, runs in CI
    python -m evals.run_intent_eval --parser llm    # the configured model (see starling/providers.py)
    python -m evals.run_intent_eval --parser llm --limit 3 --pause 5   # a cheap first try on a rate-limited key
    python -m evals.run_intent_eval --parser llm --json evals/results/ --resume   # continue an interrupted run

A model run prints one line per case as it goes. With --json, every finished
case is also saved straight away, so a run that is interrupted (Ctrl+C) or
stopped by a rate limit loses nothing: run it again with --resume.
    python -m evals.run_intent_eval --min-pass 0.4  # exit 1 if the pass rate is below 40%
    python -m evals.run_intent_eval --json out.json # write every case result

A case passes only on an exact match: the same set of (task type, zone) pairs
and the same standby set, or a refusal where a refusal is expected. In model
mode the rules fallback is switched off, so a failed model call is a failed
case and cannot be hidden by the fallback.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from starling import intent, llm_log, providers
from starling.intent import IntentError, LLMCall
from starling.spec import MissionSpec, validate_spec

CASES_PATH = Path(__file__).with_name("intent_cases.jsonl")
REJECT = "reject"

# a parser takes a command and returns (spec, model calls made); it raises
# IntentError to refuse, and anything else it raises is scored as an error
Parser = Callable[[str], tuple[MissionSpec, tuple[LLMCall, ...]]]


@dataclass(frozen=True)
class Expected:
    reject: bool
    tasks: frozenset[tuple[str, str]] = frozenset()
    standby: frozenset[str] = frozenset()


@dataclass
class CaseResult:
    id: str
    tags: list[str]
    command: str
    expected: str
    got: str
    outcome: str           # "spec" | "reject" | "error"
    passed: bool
    latency_ms: float
    true_pos: int = 0      # task pairs both expected and produced
    produced: int = 0      # task pairs produced
    wanted: int = 0        # task pairs expected
    standby_ok: bool | None = None
    calls: list[dict] = field(default_factory=list)


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def expected_of(case: dict) -> Expected:
    exp = case["expect"]
    if exp == REJECT:
        return Expected(reject=True)
    # the gold spec goes through the same validator as everything else
    spec = validate_spec({"tasks": [{"type": t, "zone": z} for t, z in exp["tasks"]],
                          "standby": exp["standby"]})
    return Expected(False, _pairs(spec), frozenset(spec.standby))


def _pairs(spec: MissionSpec) -> frozenset[tuple[str, str]]:
    return frozenset((t.type, t.zone) for t in spec.tasks)


def _show(tasks: frozenset[tuple[str, str]], standby: frozenset[str]) -> str:
    text = ", ".join(f"{t}@{z}" for t, z in sorted(tasks))
    return text + (f" | standby {', '.join(sorted(standby))}" if standby else "")


def _call_dicts(calls: tuple[LLMCall, ...], case_id: str) -> list[dict]:
    return [{**dataclasses.asdict(c), "parse_id": case_id,
             "cost_usd": llm_log.cost_usd(c.model, c.input_tokens, c.output_tokens)} for c in calls]


def run_case(case: dict, parser: Parser) -> CaseResult:
    exp = expected_of(case)
    want = REJECT if exp.reject else _show(exp.tasks, exp.standby)
    base = {"id": case["id"], "tags": case["tags"], "command": case["command"], "expected": want,
            "wanted": len(exp.tasks)}
    started = time.perf_counter()
    try:
        spec, calls = parser(case["command"])
    except IntentError as e:
        ms = (time.perf_counter() - started) * 1000
        return CaseResult(**base, got=f"refused ({e})", outcome="reject", passed=exp.reject, latency_ms=ms,
                          standby_ok=None if exp.reject else False, calls=_call_dicts(e.calls, case["id"]))
    except Exception as e:  # a parser that blows up has failed the case, whatever was expected
        ms = (time.perf_counter() - started) * 1000
        calls = getattr(e, "calls", ())
        return CaseResult(**base, got=f"ERROR {type(e).__name__}: {e}", outcome="error", passed=False,
                          latency_ms=ms, standby_ok=None if exp.reject else False,
                          calls=_call_dicts(calls, case["id"]))
    ms = (time.perf_counter() - started) * 1000
    got_tasks, got_standby = _pairs(spec), frozenset(spec.standby)
    passed = (not exp.reject) and got_tasks == exp.tasks and got_standby == exp.standby
    return CaseResult(
        **base, got=_show(got_tasks, got_standby), outcome="spec", passed=passed, latency_ms=ms,
        true_pos=len(got_tasks & exp.tasks), produced=len(got_tasks),
        standby_ok=None if exp.reject else got_standby == exp.standby,
        calls=_call_dicts(calls, case["id"]),
    )


def _rate(n: int, d: int) -> float | None:
    return n / d if d else None


def score(results: list[CaseResult]) -> dict:
    spec_cases = [r for r in results if r.expected != REJECT]
    reject_cases = [r for r in results if r.expected == REJECT]
    tp = sum(r.true_pos for r in spec_cases)
    produced = sum(r.produced for r in spec_cases)
    wanted = sum(r.wanted for r in spec_cases)
    precision, recall = _rate(tp, produced), _rate(tp, wanted)
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None
    by_tag: dict[str, list[int]] = {}
    for r in results:
        for tag in r.tags:
            n = by_tag.setdefault(tag, [0, 0])
            n[0] += r.passed
            n[1] += 1
    return {
        "cases": len(results),
        "passed": sum(r.passed for r in results),
        "pass_rate": _rate(sum(r.passed for r in results), len(results)),
        "by_tag": {tag: {"passed": p, "cases": n} for tag, (p, n) in sorted(by_tag.items())},
        "spec_cases": len(spec_cases),
        "spec_exact_match": sum(r.passed for r in spec_cases),
        "task_precision": precision, "task_recall": recall, "task_f1": f1,
        "standby_correct": sum(bool(r.standby_ok) for r in spec_cases),
        "false_refusals": sum(r.outcome == "reject" for r in spec_cases),
        "reject_cases": len(reject_cases),
        "correct_refusals": sum(r.passed for r in reject_cases),
        "errors": sum(r.outcome == "error" for r in results),
        "latency_ms_p50": llm_log.percentile([r.latency_ms for r in results], 50),
        "latency_ms_p95": llm_log.percentile([r.latency_ms for r in results], 95),
    }


class RunStopped(Exception):
    """The run was cut short by a rate limit or a refused request. `results` holds the cases that finished."""

    def __init__(self, reason: str, results: list[CaseResult], why: str = "a rate limit"):
        super().__init__(reason)
        self.results, self.why = results, why


def _rate_limited(r: CaseResult) -> bool:
    return r.outcome == "error" and ("HTTP 429" in r.got or "RateLimit" in r.got)


REFUSED = ("HTTP 401", "HTTP 403", "HTTP 404", "AuthenticationError", "PermissionDeniedError", "NotFoundError")


def _refused(r: CaseResult) -> bool:
    """The endpoint turned the request away: a bad key, a blocked client or a wrong URL or model.
    Every remaining case would fail the same way, which measures the setup, not the model."""
    return r.outcome == "error" and any(marker in r.got for marker in REFUSED)


def _network_failure(r: CaseResult) -> bool:
    """The request never got an answer (timeout, connection, HTTP error): not a verdict on the model."""
    return r.outcome == "error" and bool(r.calls) and r.calls[-1].get("outcome") == "api_error"


def run(parser: Parser, cases: list[dict] | None = None, pause: float = 0.0, sleep=time.sleep,
        done: dict[str, CaseResult] | None = None, on_result=None,
        stop_on_rate_limit: bool = False) -> tuple[list[CaseResult], dict]:
    """Score `parser` on the cases.

    pause               wait between cases, for per-minute rate limits
    done                results from an earlier, interrupted run, by case id; those cases are not run
                        again, except one whose request never got an answer, which is asked again
    on_result           called as on_result(result, finished_so_far, total, resumed) after every case
    stop_on_rate_limit  raise RunStopped instead of recording a rate-limited or refused case as a failure,
                        so a run that hits a quota or a setup problem can be resumed once it is fixed,
                        rather than scored as if the model had failed
    """
    cases = cases if cases is not None else load_cases()
    done = done or {}
    results: list[CaseResult] = []
    called = 0
    for case in cases:
        resumed = case["id"] in done and not _network_failure(done[case["id"]])
        if resumed:
            result = done[case["id"]]
        else:
            if pause and called:
                sleep(pause)
            called += 1
            result = run_case(case, parser)
            if stop_on_rate_limit and _rate_limited(result):
                raise RunStopped(result.got, results)
            if stop_on_rate_limit and _refused(result):
                raise RunStopped(result.got, results, why="a refused request (check the key, URL and model)")
        results.append(result)
        if on_result:
            on_result(result, len(results), len(cases), resumed)
    return results, score(results)


def load_partial(path: Path) -> dict[str, CaseResult]:
    """Finished cases from an interrupted run (one JSON object per line), by case id."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return {row["id"]: CaseResult(**row) for row in rows}


# ----------------------------------- parsers -----------------------------------
def rules_parser(command: str) -> tuple[MissionSpec, tuple[LLMCall, ...]]:
    return intent.parse_rules(command), ()


def llm_parser(model: str | None = None, client=None, provider=None) -> Parser:
    def parse(command: str) -> tuple[MissionSpec, tuple[LLMCall, ...]]:
        # parse_llm, not parse: no rules fallback, so a model failure is visible as a failure
        return intent.parse_llm(command, client=client, model=model, provider=provider)
    return parse


# ----------------------------------- reporting -----------------------------------
def _pct(v: float | None) -> str:
    return "  n/a" if v is None else f"{100 * v:5.1f}%"


def report(label: str, results: list[CaseResult], s: dict, show_failures: bool = True) -> str:
    out = [
        f"intent -> spec eval · parser: {label} · {s['cases']} cases",
        "",
        f"  PASS  {s['passed']}/{s['cases']}  ({_pct(s['pass_rate']).strip()})",
        "",
        "  by tag",
    ]
    for tag, n in s["by_tag"].items():
        out.append(f"    {tag:<12} {n['passed']:>2}/{n['cases']:<2}  {_pct(_rate(n['passed'], n['cases']))}")
    out += [
        "",
        f"  commands that should become a spec ({s['spec_cases']})",
        f"    exact match        {s['spec_exact_match']}/{s['spec_cases']}",
        f"    task precision     {_pct(s['task_precision'])}   (share of produced tasks that were asked for)",
        f"    task recall        {_pct(s['task_recall'])}   (share of requested tasks that were produced)",
        f"    standby correct    {s['standby_correct']}/{s['spec_cases']}",
        f"    wrongly refused    {s['false_refusals']}",
        f"  commands that should be refused ({s['reject_cases']})",
        f"    correctly refused  {s['correct_refusals']}/{s['reject_cases']}",
        f"  parser errors        {s['errors']}",
    ]
    calls = [c for r in results for c in r.calls]
    if calls:
        out += ["", "  model calls"] + ["    " + line for line in
                                         llm_log.format_summary(llm_log.summarize(calls)).splitlines()]
    if show_failures:
        failed = [r for r in results if not r.passed]
        if failed:
            out += ["", f"  failures ({len(failed)})"]
            for r in failed:
                out += [f"    {r.id}  {r.command!r}",
                        f"        expected  {r.expected}",
                        f"        got       {r.got}"]
    return "\n".join(out)


NOT_CONFIGURED = """--parser llm needs a model. Set one of:
  ANTHROPIC_API_KEY                                   Claude
  GEMINI_API_KEY                                      Gemini; a free key from Google AI Studio works
  STARLING_PROVIDER=ollama STARLING_MODEL=<model>     a model running on this machine, no key
  STARLING_BASE_URL=<url> STARLING_MODEL=<model>      any OpenAI-compatible endpoint (OPENAI_API_KEY if it needs one)"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score the intent -> spec step against the golden cases.")
    ap.add_argument("--parser", choices=("rules", "llm"), default="rules")
    ap.add_argument("--provider", help=f"anthropic, gemini, ollama or openai (default: ${providers.PROVIDER_ENV}, "
                                       "or inferred from which key is set)")
    ap.add_argument("--model", help=f"model id for --parser llm (default: ${providers.MODEL_ENV}, "
                                    "or the provider's default)")
    ap.add_argument("--limit", type=int, metavar="N", help="run only the first N cases (a cheap smoke test)")
    ap.add_argument("--pause", type=float, default=0.0, metavar="SECONDS",
                    help="wait between cases, to stay under a per-minute rate limit")
    ap.add_argument("--min-pass", type=float, metavar="RATE",
                    help="exit 1 if the pass rate is below this (0-1)")
    ap.add_argument("--json", type=Path, metavar="PATH",
                    help="write every case result and the summary as JSON; give a folder to get one file per run")
    ap.add_argument("--resume", action="store_true",
                    help="with --json: skip cases already saved by an interrupted run of the same configuration")
    ap.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None,
                    help="print one line per case as it finishes (default: on for --parser llm)")
    ap.add_argument("--quiet", action="store_true", help="do not list the failing cases")
    args = ap.parse_args(argv)

    if args.parser == "llm":
        if not (args.provider or providers.configured()):
            print(NOT_CONFIGURED, file=sys.stderr)
            return 2
        try:
            llm = providers.resolve(args.provider, args.model)
        except providers.ProviderError as e:
            print(f"--parser llm: {e}", file=sys.stderr)
            return 2
        label, parser = llm.label, llm_parser(provider=llm)
    else:
        label, parser = "rules (deterministic keyword parser)", rules_parser

    cases = load_cases()
    if args.limit:
        cases = cases[:args.limit]
        label += f", first {len(cases)} cases only"

    out = args.json
    if out and (out.is_dir() or str(out).endswith(("/", "\\")) or not out.suffix):
        # a folder was given: one file per parser and settings, so runs do not overwrite each other
        out = out / (re.sub(r"[^a-z0-9.]+", "-", label.lower()).strip("-") + ".json")
    partial = out.with_name(out.name + ".partial") if out else None
    done = load_partial(partial) if (partial and args.resume) else {}
    retry = sorted(k for k, r in done.items() if _network_failure(r))
    done = {k: r for k, r in done.items() if k not in retry}  # asked again; counted as unfinished
    if partial:
        partial.parent.mkdir(parents=True, exist_ok=True)
        if not args.resume and partial.exists():
            partial.unlink()  # a fresh run starts clean

    show_progress = args.progress if args.progress is not None else args.parser == "llm"
    started, passed = time.monotonic(), 0

    def on_result(r: CaseResult, n: int, total: int, resumed: bool) -> None:
        nonlocal passed
        passed += r.passed
        if partial and not resumed:
            with partial.open("a", encoding="utf-8") as fh:  # saved as soon as it is known
                fh.write(json.dumps(dataclasses.asdict(r), ensure_ascii=False) + "\n")
        if show_progress:
            verdict = "pass " if r.passed else ("ERROR" if r.outcome == "error" else "fail ")
            took = "saved earlier" if resumed else f"{r.latency_ms / 1000:5.1f} s"
            fresh = n - len(done)
            left = (time.monotonic() - started) / fresh * (total - n) if fresh > 0 else 0
            eta = f"about {left / 60:.0f} min left" if left >= 90 else (f"about {left:.0f} s left" if left >= 5 else "")
            print(f"  [{n:>2}/{total}]  {verdict}  {r.id:<15} {took:>13}   {passed} of {n} passing   {eta}",
                  file=sys.stderr, flush=True)

    if show_progress:
        resumed_note = f", resuming after {len(done)} saved cases" if done else ""
        if retry:
            resumed_note += f" (asking again: {', '.join(retry)}, whose request got no answer last time)"
        print(f"running {len(cases)} cases through {label}{resumed_note}", file=sys.stderr, flush=True)
    try:
        results, summary = run(parser, cases, pause=args.pause, done=done, on_result=on_result,
                               stop_on_rate_limit=args.parser == "llm")
    except (KeyboardInterrupt, RunStopped) as stop:
        finished = len(load_partial(partial)) if partial else 0
        why = "interrupted" if isinstance(stop, KeyboardInterrupt) else f"stopped by {stop.why}: {stop}"
        print(f"\n{why[:800]}", file=sys.stderr)  # long enough for the quota name and the retry time
        if partial:
            print(f"{finished} of {len(cases)} cases are saved in {partial}\n"
                  "run the same command again with --resume to continue from there", file=sys.stderr)
        else:
            print("nothing was saved; pass --json PATH to make a run resumable", file=sys.stderr)
        return 130 if isinstance(stop, KeyboardInterrupt) else 3

    print(report(label, results, summary, show_failures=not args.quiet))

    if out:
        calls = [c for r in results for c in r.calls]
        out.write_text(json.dumps({
            "parser": label,
            "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "summary": summary,
            "model_calls": llm_log.summarize(calls) if calls else None,
            "cases": [dataclasses.asdict(r) for r in results],
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        if partial.exists():
            partial.unlink()
        print(f"\n  wrote {out}")

    if args.min_pass is not None and (summary["pass_rate"] or 0.0) < args.min_pass:
        print(f"\nFAIL: pass rate {_pct(summary['pass_rate']).strip()} is below the required "
              f"{100 * args.min_pass:.1f}%", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
