"""Model-call logging: cost arithmetic, the JSONL record, and the summary."""
import json

import pytest

from starling import intent, llm_log
from starling.intent import LLMCall
from starling.spec import DEFAULT_SPEC

SPEC_INPUT = json.loads(DEFAULT_SPEC.model_dump_json())


def _call(outcome="ok", ms=420.0, tokens=(1000, 100), model="claude-haiku-5-5", attempt=0, error=None):
    return LLMCall(model, attempt, outcome, ms, tokens[0], tokens[1], "tool_use", error)


def test_cost_is_tokens_times_the_listed_price():
    # 1000 in at $0.10/MTok + 100 out at $0.50/MTok
    assert llm_log.cost_usd("claude-haiku-5-5", 1000, 100) == pytest.approx(0.00015)
    assert llm_log.cost_usd("claude-sonnet-5-5", 1_000_000, 1_000_000) == pytest.approx(12.0)


def test_unknown_price_or_missing_usage_is_unknown_not_zero():
    assert llm_log.cost_usd("some-future-model", 1000, 100) is None
    assert llm_log.cost_usd("claude-haiku-5-5", None, None) is None


def test_price_can_be_overridden_from_the_environment(monkeypatch):
    monkeypatch.setenv("STARLING_PRICE_IN", "3")
    monkeypatch.setenv("STARLING_PRICE_OUT", "15")
    assert llm_log.cost_usd("some-future-model", 1_000_000, 1_000_000) == pytest.approx(18.0)


def test_record_appends_one_json_line_per_call(_isolated_llm_log):
    llm_log.record(_call(), "sweep the blocks", "p1")
    llm_log.record(_call("api_error", tokens=(None, None), error="APIStatusError: 529"), "sweep", "p2")
    lines = _isolated_llm_log.read_text().splitlines()
    assert len(lines) == 2
    first, second = (json.loads(line) for line in lines)
    assert first["outcome"] == "ok" and first["command"] == "sweep the blocks" and first["parse_id"] == "p1"
    assert first["cost_usd"] == pytest.approx(0.00015) and first["latency_ms"] == 420.0
    assert first["ts"].endswith("+00:00"), "timestamps are UTC"
    assert second["outcome"] == "api_error" and second["cost_usd"] is None
    assert second["error"] == "APIStatusError: 529"


def test_logging_can_be_switched_off(monkeypatch, tmp_path):
    monkeypatch.setenv(llm_log.LOG_ENV, "off")
    assert llm_log.record(_call(), "sweep", "p1") is None
    assert llm_log.read() == []


def test_summary_counts_outcomes_latency_tokens_and_cost():
    calls = [_call(ms=100), _call(ms=200), _call("rejected", ms=300),
             _call("schema_invalid", ms=400, error="dup"), _call(ms=500, attempt=1),
             _call("api_error", ms=50, tokens=(None, None), error="boom")]
    for i, c in enumerate(calls):
        llm_log.record(c, "cmd", f"p{min(i, 4)}")
    s = llm_log.summarize(llm_log.read())
    assert s["calls"] == 6 and s["parses"] == 5 and s["repair_turns"] == 1
    assert s["outcomes"] == {"api_error": 1, "ok": 3, "rejected": 1, "schema_invalid": 1}
    assert s["failures"] == 2, "a refusal is the model doing its job; the other two are failures"
    assert s["failure_rate_pct"] == pytest.approx(100 * 2 / 6)
    assert (s["latency_ms_p50"], s["latency_ms_p95"]) == (200, 500)
    assert (s["input_tokens"], s["output_tokens"]) == (5000, 500)
    assert s["cost_usd"] == pytest.approx(5 * 0.00015) and s["calls_without_a_price"] == 1
    text = llm_log.format_summary(s)
    assert "failures         2  (33.3% of calls)" in text and "p95 500 ms" in text


def test_empty_log_summarises_cleanly():
    assert llm_log.format_summary(llm_log.summarize([])) == "no model calls logged"


def test_percentile_is_nearest_rank():
    assert llm_log.percentile([], 50) is None
    assert llm_log.percentile([7], 95) == 7
    assert llm_log.percentile(list(range(1, 101)), 95) == 95


# --- the intent layer writes the log itself; nothing has to remember to call it ---
anthropic = pytest.importorskip("anthropic")
httpx = pytest.importorskip("httpx2")


def _client(*bodies):
    queue = list(bodies)

    def handler(request):
        nxt = queue.pop(0)
        return nxt if isinstance(nxt, httpx.Response) else httpx.Response(200, json=nxt)

    return anthropic.Anthropic(api_key="test-key", max_retries=0,
                               http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def _message(tool_input, usage=(900, 60)):
    return {"id": "msg", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": intent.SUBMIT_TOOL,
                         "input": tool_input}],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": usage[0], "output_tokens": usage[1]}}


def test_a_repaired_parse_logs_both_calls_under_one_parse_id():
    duplicated = {"tasks": [SPEC_INPUT["tasks"][0]] * 2, "standby": []}
    intent.parse("sweep the blocks", client=_client(_message(duplicated), _message(SPEC_INPUT)))
    first, second = llm_log.read()
    assert first["parse_id"] == second["parse_id"]
    assert [(r["attempt"], r["outcome"]) for r in (first, second)] == [(0, "schema_invalid"), (1, "ok")]
    assert "duplicate task" in first["error"]
    assert first["cost_usd"] == pytest.approx((900 * 0.10 + 60 * 0.50) / 1e6), "a failed call still costs"


def test_a_failed_api_call_is_logged_with_its_error_and_latency():
    boom = httpx.Response(500, json={"type": "error", "error": {"type": "api_error", "message": "boom"}})
    result = intent.parse("sweep the blocks", client=_client(boom))
    assert result.source == "rules"
    (entry,) = llm_log.read()
    assert entry["outcome"] == "api_error" and entry["error"] and entry["latency_ms"] >= 0
    assert entry["input_tokens"] is None and entry["cost_usd"] is None
