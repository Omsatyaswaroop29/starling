"""Intent layer. The model path runs through the real Anthropic SDK with its
HTTP transport replaced, so request construction and response parsing are the
SDK's own; only the network is faked."""
import json
import logging

import pytest

from starling import intent
from starling.intent import IntentError, LLMFailure
from starling.spec import DEFAULT_SPEC

anthropic = pytest.importorskip("anthropic")
httpx = pytest.importorskip("httpx2")  # the HTTP library the SDK is built on

DEFAULT_COMMAND = ("Sweep the four blocks, run thermal over the collapse, map the corridor, "
                   "keep one on standby.")
SPEC_INPUT = json.loads(DEFAULT_SPEC.model_dump_json())


def _message(*blocks, stop_reason="tool_use", usage=(900, 60)):
    return {
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
        "content": list(blocks), "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": usage[0], "output_tokens": usage[1]},
    }


def _tool_use(name, tool_input, tool_id="toolu_1"):
    return {"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}


def _client(*responses):
    """An SDK client whose transport replays `responses` in order and records the requests."""
    queue, requests = list(responses), []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        nxt = queue.pop(0)
        if isinstance(nxt, httpx.Response):
            return nxt
        return httpx.Response(200, json=nxt)

    client = anthropic.Anthropic(api_key="test-key", max_retries=0,
                                 http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return client, requests


# ------------------------------- rules parser -------------------------------
def test_rules_parser_handles_the_default_command():
    assert intent.parse_rules(DEFAULT_COMMAND) == DEFAULT_SPEC


def test_rules_parser_refuses_instead_of_inventing_a_mission():
    with pytest.raises(IntentError, match="no recognisable task"):
        intent.parse_rules("order twelve pizzas for the night shift")


def test_parse_uses_rules_when_no_model_is_configured(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = intent.parse(DEFAULT_COMMAND)
    assert (result.source, result.llm_error, result.calls) == ("rules", None, ())


# -------------------------------- model path --------------------------------
def test_model_request_uses_strict_tools_and_the_configured_model(monkeypatch):
    monkeypatch.setenv(intent.MODEL_ENV, "claude-sonnet-5-5")
    client, requests = _client(_message(_tool_use(intent.SUBMIT_TOOL, SPEC_INPUT)))
    intent.parse(DEFAULT_COMMAND, client=client)
    (req,) = requests
    assert req["model"] == "claude-sonnet-5-5"
    assert req["tool_choice"] == {"type": "auto"}, "forced tool choice is a 400 on several current models"
    assert [t["name"] for t in req["tools"]] == [intent.SUBMIT_TOOL, intent.REJECT_TOOL]
    assert all(t["strict"] is True for t in req["tools"])
    assert req["messages"] == [{"role": "user", "content": DEFAULT_COMMAND}]
    assert not {"temperature", "top_p", "top_k"} & set(req), "current models reject sampling parameters"


def test_default_model_is_used_when_none_is_configured(monkeypatch):
    monkeypatch.delenv(intent.MODEL_ENV, raising=False)
    client, requests = _client(_message(_tool_use(intent.SUBMIT_TOOL, SPEC_INPUT)))
    intent.parse(DEFAULT_COMMAND, client=client)
    assert requests[0]["model"] == intent.DEFAULT_MODEL


def test_valid_tool_call_becomes_a_validated_spec():
    client, _ = _client(_message(_tool_use(intent.SUBMIT_TOOL, SPEC_INPUT), usage=(912, 71)))
    result = intent.parse(DEFAULT_COMMAND, client=client)
    assert (result.source, result.spec, result.llm_error) == ("llm", DEFAULT_SPEC, None)
    (call,) = result.calls
    assert (call.outcome, call.attempt, call.input_tokens, call.output_tokens) == ("ok", 0, 912, 71)
    assert call.stop_reason == "tool_use" and call.latency_ms >= 0


def test_model_rejection_is_final_and_is_not_retried_with_rules():
    # the rules parser would happily turn "block" into four sweeps; the model's refusal must win
    client, requests = _client(_message(_tool_use(intent.REJECT_TOOL, {"reason": "Block 9 does not exist."})))
    with pytest.raises(IntentError, match="command rejected: Block 9 does not exist") as exc:
        intent.parse("sweep block 9", client=client)
    assert [c.outcome for c in exc.value.calls] == ["rejected"]
    assert len(requests) == 1


def test_invalid_spec_is_sent_back_once_with_the_reason_and_can_be_repaired():
    duplicated = {"tasks": [SPEC_INPUT["tasks"][0]] * 2, "standby": []}
    client, requests = _client(
        _message(_tool_use(intent.SUBMIT_TOOL, duplicated, "toolu_bad")),
        _message(_tool_use(intent.SUBMIT_TOOL, SPEC_INPUT, "toolu_good")),
    )
    result = intent.parse(DEFAULT_COMMAND, client=client)
    assert result.source == "llm" and result.spec == DEFAULT_SPEC
    assert [(c.attempt, c.outcome) for c in result.calls] == [(0, "schema_invalid"), (1, "ok")]
    assert "duplicate task: sweep at BLK-1" in result.calls[0].error

    repair = requests[1]["messages"]
    assert [m["role"] for m in repair] == ["user", "assistant", "user"]
    assert repair[1]["content"][0]["id"] == "toolu_bad", "the model's own call is replayed to it"
    (tool_result,) = repair[2]["content"]
    assert (tool_result["type"], tool_result["tool_use_id"], tool_result["is_error"]) == \
        ("tool_result", "toolu_bad", True)
    assert "duplicate task: sweep at BLK-1" in tool_result["content"]


def test_persistently_invalid_spec_is_logged_and_falls_back_to_rules(caplog):
    all_standby = {"tasks": SPEC_INPUT["tasks"], "standby": ["ALPHA", "BRAVO", "CHARLIE", "DELTA"]}
    bad = _message(_tool_use(intent.SUBMIT_TOOL, all_standby))
    client, requests = _client(bad, bad)
    with caplog.at_level(logging.WARNING, logger="starling.intent"):
        result = intent.parse(DEFAULT_COMMAND, client=client)
    assert len(requests) == 2, "one repair attempt, then stop"
    assert result.source == "rules" and result.spec == DEFAULT_SPEC
    assert result.llm_error.startswith("schema_invalid:") and "every unit is on standby" in result.llm_error
    assert [c.outcome for c in result.calls] == ["schema_invalid", "schema_invalid"]
    assert "LLM intent parse failed (schema_invalid)" in caplog.text


def test_api_error_is_logged_and_recorded_not_swallowed(caplog):
    overloaded = httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error",
                                                                         "message": "Overloaded"}})
    client, _ = _client(overloaded)
    with caplog.at_level(logging.WARNING, logger="starling.intent"):
        result = intent.parse(DEFAULT_COMMAND, client=client)
    assert result.source == "rules"
    assert result.llm_error.startswith("api_error:")
    (call,) = result.calls
    assert call.outcome == "api_error" and call.input_tokens is None
    assert "LLM intent parse failed (api_error)" in caplog.text


def test_text_only_reply_is_a_recorded_failure():
    client, _ = _client(_message({"type": "text", "text": "Sure, sweeping now!"}, stop_reason="end_turn"))
    result = intent.parse(DEFAULT_COMMAND, client=client)
    assert result.source == "rules"
    assert result.llm_error.startswith("no_tool_call:") and "end_turn" in result.llm_error


def test_fallback_can_be_disabled():
    client, _ = _client(_message({"type": "text", "text": "hello"}, stop_reason="end_turn"))
    with pytest.raises(IntentError, match="model could not produce a spec") as exc:
        intent.parse(DEFAULT_COMMAND, client=client, fallback=False)
    assert [c.outcome for c in exc.value.calls] == ["no_tool_call"]


def test_model_failure_on_a_command_rules_cannot_parse_still_raises():
    client, _ = _client(httpx.Response(500, json={"type": "error", "error": {"type": "api_error",
                                                                               "message": "boom"}}))
    with pytest.raises(IntentError, match="no recognisable task") as exc:
        intent.parse("order twelve pizzas", client=client)
    assert [c.outcome for c in exc.value.calls] == ["api_error"], "the failed call is still reported"


def test_parse_llm_raises_llm_failure_directly():
    client, _ = _client(_message({"type": "text", "text": "hi"}, stop_reason="end_turn"))
    with pytest.raises(LLMFailure) as exc:
        intent.parse_llm(DEFAULT_COMMAND, client=client)
    assert exc.value.kind == "no_tool_call"


@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_blank_command_is_refused_before_any_model_call(blank):
    client, requests = _client()
    with pytest.raises(IntentError, match="empty command"):
        intent.parse(blank, client=client)
    with pytest.raises(IntentError, match="empty command"):
        intent.parse_rules(blank)
    assert requests == []
