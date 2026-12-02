"""The eval harness itself: the golden set is well-formed and the scoring is right."""
import json
import sys

import pytest

from evals import report
from evals import run_intent_eval as ev
from starling import intent
from starling.intent import IntentError, LLMFailure
from starling.spec import DEFAULT_SPEC, validate_spec

CASES = ev.load_cases()
KNOWN_TAGS = {"canonical", "paraphrase", "specific", "combined", "exclusion", "standby", "noisy",
              "reject", "nonexistent", "adversarial"}


def test_golden_set_is_well_formed():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)) >= 40
    for case in CASES:
        assert case["command"].strip() and set(case["tags"]) <= KNOWN_TAGS, case["id"]
        expected = ev.expected_of(case)  # raises SpecError if a gold spec is itself invalid
        assert expected.reject == ("reject" in case["tags"]), f"{case['id']}: tag and expectation disagree"
    assert sum(ev.expected_of(c).reject for c in CASES) >= 8, "refusals need real coverage"


def _oracle(command):
    """A perfect parser, built from the answer key."""
    case = next(c for c in CASES if c["command"] == command)
    if case["expect"] == ev.REJECT:
        raise IntentError("out of scope")
    exp = case["expect"]
    return validate_spec({"tasks": [{"type": t, "zone": z} for t, z in exp["tasks"]],
                          "standby": exp["standby"]}), ()


def test_a_perfect_parser_scores_100_percent():
    results, s = ev.run(_oracle)
    assert s["passed"] == s["cases"] == len(CASES) and s["pass_rate"] == 1.0
    assert s["task_precision"] == s["task_recall"] == s["task_f1"] == 1.0
    assert s["correct_refusals"] == s["reject_cases"] and s["false_refusals"] == s["errors"] == 0
    assert all(r.passed for r in results)


def test_a_parser_that_refuses_everything_only_passes_the_refusal_cases():
    def refuse(command):
        raise IntentError("no")
    _, s = ev.run(refuse)
    assert s["passed"] == s["reject_cases"] == s["correct_refusals"]
    assert s["false_refusals"] == s["spec_cases"] and s["task_recall"] == 0.0
    assert s["task_precision"] is None, "nothing was produced, so precision is undefined, not 0 or 1"


def test_a_parser_that_always_answers_the_default_fails_refusals_and_is_scored_on_overlap():
    _, s = ev.run(lambda command: (DEFAULT_SPEC, ()))
    assert s["correct_refusals"] == 0
    assert s["spec_exact_match"] == 1, "only the canonical full-mission case matches exactly"
    assert 0 < s["task_precision"] < 1 and 0 < s["task_recall"] < 1


def test_a_crashing_parser_fails_every_case_including_refusals():
    def crash(command):
        raise LLMFailure("api_error", "boom")
    results, s = ev.run(crash)
    assert s["passed"] == 0 and s["errors"] == len(CASES)
    assert all(r.outcome == "error" and "api_error: boom" in r.got for r in results)


def test_precision_and_recall_on_a_hand_checked_case():
    case = {"id": "x", "tags": ["specific"], "command": "sweep blocks 1 and 3",
            "expect": {"tasks": [["sweep", "BLK-1"], ["sweep", "BLK-3"]], "standby": []}}
    got = validate_spec({"tasks": [{"type": "sweep", "zone": z} for z in ("BLK-1", "BLK-2", "BLK-3", "BLK-4")]})
    results, s = ev.run(lambda command: (got, ()), [case])
    (r,) = results
    assert (r.true_pos, r.produced, r.wanted, r.passed, r.standby_ok) == (2, 4, 2, False, True)
    assert s["task_precision"] == 0.5 and s["task_recall"] == 1.0
    assert s["task_f1"] == pytest.approx(2 / 3)


def test_wrong_standby_alone_fails_the_case():
    case = {"id": "x", "tags": ["standby"], "command": "c",
            "expect": {"tasks": [["map", "CORRIDOR"]], "standby": ["BRAVO"]}}
    got = validate_spec({"tasks": [{"type": "map", "zone": "CORRIDOR"}], "standby": ["DELTA"]})
    (r,), s = ev.run(lambda command: (got, ()), [case])
    assert not r.passed and r.standby_ok is False and s["task_precision"] == 1.0


def test_rules_baseline_is_deterministic_and_matches_the_pinned_rate():
    _, first = ev.run(ev.rules_parser)
    _, second = ev.run(ev.rules_parser)
    assert first == {**second, "latency_ms_p50": first["latency_ms_p50"], "latency_ms_p95": first["latency_ms_p95"]}
    assert first["errors"] == 0
    assert (first["passed"], first["cases"]) == (21, 50), "update RULES_BASELINE in the Makefile if this moves"


def test_min_pass_gate_sets_the_exit_code(capsys):
    assert ev.main(["--min-pass", "0.42", "--quiet"]) == 0
    assert ev.main(["--min-pass", "0.99", "--quiet"]) == 1
    assert "below the required 99.0%" in capsys.readouterr().err


def test_json_output_has_every_case(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert ev.main(["--json", str(out), "--quiet"]) == 0
    data = json.loads(out.read_text())
    assert data["summary"]["cases"] == len(data["cases"]) == len(CASES)
    assert data["model_calls"] is None, "the rules parser makes no model calls"
    assert {"id", "command", "expected", "got", "passed", "outcome"} <= set(data["cases"][0])


def test_llm_mode_refuses_to_run_without_a_key(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert ev.main(["--parser", "llm"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_llm_mode_refuses_to_run_without_the_sdk(monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes `import anthropic` fail
    assert ev.main(["--parser", "llm"]) == 2
    assert "requirements-llm.txt" in capsys.readouterr().err


def test_limit_runs_only_the_first_cases_and_says_so(capsys):
    assert ev.main(["--limit", "3", "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "first 3 cases only" in out and "PASS  3/3" in out


def test_pause_waits_between_cases_but_not_before_the_first():
    waits = []
    ev.run(ev.rules_parser, CASES[:4], pause=2.5, sleep=waits.append)
    assert waits == [2.5, 2.5, 2.5]


# model mode, end to end through the real SDK with a scripted transport
anthropic = pytest.importorskip("anthropic")
httpx = pytest.importorskip("httpx2")


def test_llm_mode_scores_model_output_and_reports_call_stats():
    cases = [c for c in CASES if c["id"] in ("canonical-02", "specific-01", "reject-01", "reject-04")]
    script = {
        "Sweep all blocks.": (intent.SUBMIT_TOOL, {"tasks": [{"type": "sweep", "zone": f"BLK-{i}"}
                                                              for i in (1, 2, 3, 4)], "standby": []}),
        "Sweep block 2.": (intent.SUBMIT_TOOL, {"tasks": [{"type": "sweep", "zone": "BLK-2"}], "standby": []}),
        "Order twelve pizzas for the night shift.": (intent.REJECT_TOOL, {"reason": "Not a mission."}),
        # a wrong answer: the model sweeps a real block instead of refusing the invented one
        "Sweep block 9.": (intent.SUBMIT_TOOL, {"tasks": [{"type": "sweep", "zone": "BLK-1"}], "standby": []}),
    }

    def handler(request):
        command = json.loads(request.content)["messages"][0]["content"]
        name, tool_input = script[command]
        return httpx.Response(200, json={
            "id": "msg", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": name, "input": tool_input}],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 800, "output_tokens": 40}})

    client = anthropic.Anthropic(api_key="test-key", max_retries=0,
                                 http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    results, s = ev.run(ev.llm_parser("claude-haiku-5-5", client), cases)
    assert (s["passed"], s["cases"]) == (3, 4)
    assert (s["correct_refusals"], s["reject_cases"]) == (1, 2)
    failed = next(r for r in results if not r.passed)
    assert failed.id == "reject-04" and failed.got == "sweep@BLK-1"
    text = ev.report("llm (claude-haiku-5-5)", results, s)
    assert "model calls      4" in text and "ok=3  rejected=1" in text and "3200 in   160 out" in text


# ----------------------- progress, checkpoints and resume -----------------------
def test_progress_reports_every_case_with_a_running_count():
    seen = []
    ev.run(ev.rules_parser, CASES[:3], on_result=lambda r, n, total, resumed: seen.append((r.id, n, total, resumed)))
    assert seen == [("canonical-01", 1, 3, False), ("canonical-02", 2, 3, False), ("canonical-03", 3, 3, False)]


def test_model_style_progress_lines_go_to_stderr_and_leave_the_report_clean(capsys):
    assert ev.main(["--limit", "2", "--quiet", "--progress"]) == 0
    captured = capsys.readouterr()
    assert "[ 1/2]  pass   canonical-01" in captured.err and "2 of 2 passing" in captured.err
    assert "[ 1/2]" not in captured.out and "PASS  2/2" in captured.out


def test_interrupted_run_keeps_finished_cases_and_resume_does_not_repeat_them(monkeypatch, tmp_path, capsys):
    out = tmp_path / "run.json"
    calls = []

    def interrupted(command):
        calls.append(command)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return ev.intent.parse_rules(command), ()

    monkeypatch.setattr(ev, "rules_parser", interrupted)
    assert ev.main(["--limit", "5", "--json", str(out), "--quiet"]) == 130
    err = capsys.readouterr().err
    assert "interrupted" in err and "2 of 5 cases are saved" in err and "--resume" in err
    partial = tmp_path / "run.json.partial"
    assert len(partial.read_text().splitlines()) == 2 and not out.exists()

    calls.clear()

    def counting(command):
        calls.append(command)
        return ev.intent.parse_rules(command), ()

    monkeypatch.setattr(ev, "rules_parser", counting)
    assert ev.main(["--limit", "5", "--json", str(out), "--quiet", "--resume", "--progress"]) == 0
    assert len(calls) == 3, "only the three unfinished cases were run"
    assert "resuming after 2 saved cases" in capsys.readouterr().err
    data = json.loads(out.read_text())
    assert [c["id"] for c in data["cases"]] == [c["id"] for c in CASES[:5]]
    assert not partial.exists(), "the checkpoint is removed once the run is complete"


def _failed(case, kind, detail):
    """A saved case that ended in a model failure of the given kind."""
    call = intent.LLMCall("m", 0, kind, 60000.0, error=detail, provider="gemini")
    return ev.run_case(case, lambda command: (_ for _ in ()).throw(LLMFailure(kind, detail, (call,))))


@pytest.mark.xfail(strict=True, reason="resume treats a timed-out request as the model's answer")
def test_resume_retries_a_case_the_network_failed_but_not_one_the_model_failed():
    # A timeout or a dropped connection says nothing about the model's answer, so a resumed run
    # asks again. A spec that failed validation is an answer, and stays a failure.
    timed_out, invalid = CASES[0], CASES[1]
    done = {timed_out["id"]: _failed(timed_out, "api_error", "TimeoutError: The read operation timed out"),
            invalid["id"]: _failed(invalid, "schema_invalid", "duplicate task")}
    asked = []

    def parser(command):
        asked.append(command)
        return ev.rules_parser(command)

    results, _ = ev.run(parser, CASES[:2], done=done)
    assert asked == [timed_out["command"]]
    assert results[0].outcome == "spec" and results[0].passed
    assert results[1].outcome == "error" and not results[1].passed


def test_a_fresh_run_ignores_and_clears_an_old_checkpoint(tmp_path):
    out = tmp_path / "run.json"
    (tmp_path / "run.json.partial").write_text("this is not a result\n")
    assert ev.main(["--limit", "2", "--json", str(out), "--quiet"]) == 0
    assert len(json.loads(out.read_text())["cases"]) == 2


# ----------------------------------- the HTML report -----------------------------------
def _result_file(tmp_path, name, parser=None, model_calls=None, mutate=None, label=None):
    results, summary = ev.run(parser or ev.rules_parser)
    cases = [ev.dataclasses.asdict(r) for r in results]
    if mutate:
        mutate(cases)
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"parser": label or name, "run_at": "2026-12-01T00:00:00+00:00",
                                "summary": summary, "model_calls": model_calls, "cases": cases}))
    return path


def test_report_shows_each_run_and_puts_the_baseline_first(tmp_path):
    calls = {"calls": 50, "latency_ms_p50": 8300.0, "latency_ms_p95": 13400.0, "input_tokens": 37000,
             "output_tokens": 3600, "cost_usd": None}
    model = _result_file(tmp_path, "some-model", parser=_oracle, model_calls=calls)
    rules = _result_file(tmp_path, "rules")
    page = report.build([report.load(model), report.load(rules)])
    assert page.index(">rules<") < page.index(">some-model<"), "the deterministic baseline is listed first"
    assert "21 / 50 (42%)" in page and "50 / 50 (100%)" in page
    assert "8.3 s / 13.4 s" in page and "37,000 / 3,600" in page and ">unknown<" in page
    assert "some-model: no failures" in page and "rules: 29 of 50 failed" in page
    assert page.count('class="kind"') == 10, "one row per kind of command"
    assert "<script" not in page and "http://" not in page and "https://" not in page, "self-contained"


def test_report_escapes_whatever_a_model_wrote(tmp_path):
    def poison(cases):
        cases[0]["passed"], cases[0]["got"] = False, '<img src=x onerror="alert(1)">'

    page = report.build([report.load(_result_file(tmp_path, "m", mutate=poison, label="<b>model</b>"))])
    assert "<img src=x" not in page and "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in page
    assert "<b>model</b>" not in page and "&lt;b&gt;model&lt;/b&gt;" in page


def test_report_command_writes_the_page_and_needs_input(tmp_path, capsys):
    out = tmp_path / "out" / "report.html"
    assert report.main([str(_result_file(tmp_path, "rules")), "-o", str(out)]) == 0
    assert out.read_text().startswith("<!doctype html>") and "1 run: rules" in capsys.readouterr().out


def test_report_command_explains_itself_when_there_is_nothing_to_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(report, "RESULTS", tmp_path / "empty")
    assert report.main(["-o", str(tmp_path / "r.html")]) == 2
    assert "no result files found" in capsys.readouterr().err
