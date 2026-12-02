"""The README makes claims. These tests re-derive each one from the code, so a
number that has gone stale fails the build instead of misleading a reader."""
import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import bench
from evals import run_intent_eval as ev
from starling import demo, intent, llm_log, providers

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_quoted_demo_output_is_what_the_demo_prints(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    lines = []
    demo.run(out=lines.append)
    printed = "\n".join(lines).split("\n", 2)[2].strip()  # drop the title line and the blank after it
    quoted = README.split("```text\n", 1)[1].split("```", 1)[0].strip()
    assert quoted == printed


def test_benchmark_numbers_are_current():
    r = bench.run()
    q, o = r["quality"], r["optimality"]
    assert f"{-q['makespan_change_pct']:.1f}% shorter" in README
    assert f"{-q['travel_change_pct']:.1f}% less" in README
    assert f"{o['mean_optimality_gap_pct']:.1f}% on average" in README
    assert f"({q['trials']} random instances, {q['agents']} agents, {q['tasks']} tasks)" in README
    assert f"({o['trials']} random instances, {o['agents']} agents, {o['tasks']} tasks)" in README
    for built_in, random_worlds in zip(r["recovery_builtin"], r["recovery_random"], strict=True):
        pct = f"{built_in['recovered_pct']:.1f}".removesuffix(".0") if built_in["recovered_pct"] == 100 \
            else f"{built_in['recovered_pct']:.1f}"
        row = (f"| {built_in['losses']} | {pct}% ({built_in['recovered']} of {built_in['cases']}) "
               f"| {random_worlds['recovered_pct']:.1f}% |")
        assert row in README, row
    audited = sum(row["cases"] for key in ("recovery_builtin", "recovery_random") for row in r[key])
    assert f"all {audited:,} recoveries" in README
    assert sum(row["wrong_escalations"] + row["bad_assignments"]
               for key in ("recovery_builtin", "recovery_random") for row in r[key]) == 0


def test_eval_numbers_are_current():
    _, s = ev.run(ev.rules_parser)
    tags = s["by_tag"]

    def cell(tag):
        return f"{tags[tag]['passed']} / {tags[tag]['cases']}"

    row = (f"| Rules (deterministic keywords) | **{s['passed']} / {s['cases']} ({100 * s['pass_rate']:.0f}%)** | "
           f"{cell('canonical')} | {cell('paraphrase')} | {cell('specific')} | {cell('exclusion')} | "
           f"{s['correct_refusals']} / {s['reject_cases']} |")
    assert row in README, row
    assert f"holds {s['cases']} commands" in README
    assert f"CI fails if it drops below {s['passed']}." in README
    design = (ROOT / "docs" / "DESIGN.md").read_text(encoding="utf-8")
    assert f"the measured floor ({s['passed']}/{s['cases']})" in design
    makefile = (ROOT / "Makefile").read_text()
    assert f"RULES_BASELINE ?= {s['pass_rate']:.2f}" in makefile, "the CI gate and the README must agree"


RECORDED = ROOT / "evals" / "recorded" / "gpt-oss-120b-via-groq-2026-12-02.json"


def test_recorded_model_run_is_regraded_and_matches_the_readme():
    """A model's answers cannot be reproduced in CI, but they can be re-graded: the recording
    must match today's answer key case by case, and the README must quote its numbers."""
    data = json.loads(RECORDED.read_text(encoding="utf-8"))
    key = {c["id"]: c for c in ev.load_cases()}
    results = [ev.CaseResult(**c) for c in data["cases"]]
    assert [r.id for r in results] == list(key), "the recording covers the current golden set, in order"
    for r in results:
        exp = ev.expected_of(key[r.id])
        want = ev.REJECT if exp.reject else ev._show(exp.tasks, exp.standby)
        assert r.command == key[r.id]["command"] and r.expected == want, r.id
        regraded = (r.outcome == "reject" and exp.reject) or (r.outcome == "spec" and r.got == want)
        assert r.passed == regraded, r.id
    s = ev.score(results)
    assert s == data["summary"]
    tags = s["by_tag"]

    def cell(tag):
        return f"{tags[tag]['passed']} / {tags[tag]['cases']}"

    row = (f"| gpt-oss-120b, open weights, via Groq (one recorded run) | **{s['passed']} / {s['cases']} "
           f"({100 * s['pass_rate']:.0f}%)** | {cell('canonical')} | {cell('paraphrase')} | {cell('specific')} | "
           f"{cell('exclusion')} | {s['correct_refusals']} / {s['reject_cases']} |")
    assert row in README, row
    m = data["model_calls"]
    stated = (f"{m['calls']} calls, {m['repair_turns']} repair turns, {m['failures']} failed calls,\n"
              f"p50 latency {m['latency_ms_p50'] / 1000:.2f} s, p95 {m['latency_ms_p95'] / 1000:.1f} s, "
              f"{m['input_tokens']:,} input and {m['output_tokens']:,} output tokens")
    assert stated in README, stated
    assert m["cost_usd"] is None and "Cost is not recorded" in README
    design = (ROOT / "docs" / "DESIGN.md").read_text(encoding="utf-8")
    assert f"at {s['passed']}/{s['cases']}; that recording is in `evals/recorded/`" in design
    (miss,) = [r for r in results if not r.passed]
    assert f'"{miss.command}"' in README.replace("\n", " ")


def test_stated_test_count_is_the_collected_test_count():
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-o", "addopts=", "-p", "no:cacheprovider"],
        cwd=ROOT, capture_output=True, text=True, timeout=120).stdout
    collected = int(re.search(r"(\d+) tests? collected", out).group(1))
    stated = {int(n) for n in re.findall(r"(\d+) tests\b", README)}
    assert stated == {collected}, f"README says {sorted(stated)}, pytest collects {collected}"


def test_model_and_log_details_match_the_code():
    assert f"| Claude | `ANTHROPIC_API_KEY` (and `pip install -r requirements-llm.txt`) | " \
           f"`{providers.ANTHROPIC_DEFAULT_MODEL}` |" in README
    assert f"| Gemini | `GEMINI_API_KEY` | `{providers.GEMINI_DEFAULT_MODEL}` |" in README
    for name in (providers.PROVIDER_ENV, providers.MODEL_ENV, providers.BASE_URL_ENV, providers.EFFORT_ENV):
        assert f"`{name}`" in README
    assert f"`{intent.SUBMIT_TOOL}`" in README and f"`{intent.REJECT_TOOL}`" in README
    assert f"`{llm_log.DEFAULT_PATH}`" in README
    for outcome in ("ok", "rejected", "schema_invalid", "no_tool_call", "api_error"):
        assert f"`{outcome}`" in README
    logged = {f.name for f in dataclasses.fields(intent.LLMCall)}
    assert {"provider", "retries", "latency_ms", "input_tokens", "output_tokens"} <= logged
    for target in ("eval-llm:", "eval-llm-smoke:", "EVAL_PAUSE ?="):
        assert target in (ROOT / "Makefile").read_text()


LINKED = sorted({a or b for a, b in re.findall(r'(?:src|srcset)="([^"]+)"|\]\(((?:docs|evals|tests)/[^)]+)\)', README)})


@pytest.mark.parametrize("target", LINKED)
def test_files_the_readme_points_to_exist(target):
    assert (ROOT / target).is_file(), target


def test_layout_section_lists_real_paths():
    block = README.split("## Layout", 1)[1].split("```text\n", 1)[1].split("```", 1)[0]
    parent = ROOT
    for line in block.splitlines():
        name = line.split()[0]
        if not line.startswith(" "):
            assert (ROOT / name).exists(), name
            parent = ROOT / name
        else:
            assert (parent / name).exists(), f"{parent.name}/{name}"
