"""The eval harness itself: the golden set is well-formed and the scoring is right."""
import json
import sys

import pytest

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
