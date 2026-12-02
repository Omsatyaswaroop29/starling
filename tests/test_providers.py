"""The OpenAI-compatible provider, exercised over real HTTP against a local
server that speaks the chat-completions shape. Nothing here needs a key or the
network, and nothing is mocked below the socket."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from evals import run_intent_eval as ev
from starling import intent, llm_log, providers
from starling.intent import IntentError, LLMFailure
from starling.providers import OpenAICompatibleProvider, ProviderError, portable_schema
from starling.spec import DEFAULT_SPEC

COMMAND = "Sweep the four blocks, run thermal over the collapse, map the corridor, keep one on standby."
SPEC = json.loads(DEFAULT_SPEC.model_dump_json())


def completion(*tool_calls, content=None, finish="tool_calls", usage=(700, 45)):
    return {"id": "chatcmpl-1", "object": "chat.completion", "model": "test-model",
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": content, "tool_calls": list(tool_calls)}}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": sum(usage)}}


def call(name, arguments, call_id="call_abc", **extra):
    args = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}, **extra}


class FakeEndpoint:
    """A local chat-completions server that replays scripted replies and records requests."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                scripted = outer.replies.pop(0) if outer.replies else (500, {"error": "script empty"}, {})
                status, payload, headers = scripted
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def provider(self, api_key="test-key", name="gemini", **kw):
        kw.setdefault("sleep", lambda s: None)
        return OpenAICompatibleProvider("test-model", self.base_url, api_key, name=name, **kw)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def endpoint():
    made = []

    def make(*replies):
        made.append(FakeEndpoint(*[(r if isinstance(r, tuple) else (200, r, {})) for r in replies]))
        return made[-1]

    yield make
    for e in made:
        e.close()


# ------------------------------- the request -------------------------------
def test_request_is_a_plain_chat_completion_with_function_tools(endpoint):
    ep = endpoint(completion(call(intent.SUBMIT_TOOL, SPEC)))
    intent.parse(COMMAND, provider=ep.provider())
    (req,) = ep.requests
    assert req["path"] == "/v1/chat/completions"
    assert req["headers"]["Authorization"] == "Bearer test-key"
    body = req["body"]
    assert set(body) == {"model", "messages", "tools", "tool_choice"}, "nothing a strict endpoint could reject"
    assert body["model"] == "test-model" and body["tool_choice"] == "auto"
    assert body["messages"] == [{"role": "system", "content": intent.SYSTEM_PROMPT},
                                {"role": "user", "content": COMMAND}]
    names = [t["function"]["name"] for t in body["tools"]]
    assert names == [intent.SUBMIT_TOOL, intent.REJECT_TOOL] and all(t["type"] == "function" for t in body["tools"])
    params = body["tools"][0]["function"]["parameters"]
    assert "additionalProperties" not in json.dumps(params), "not every endpoint accepts it"
    assert params["properties"]["tasks"]["items"]["properties"]["zone"]["enum"] == \
        ["BLK-1", "BLK-2", "BLK-3", "BLK-4", "COLLAPSE", "CORRIDOR"]


@pytest.mark.xfail(strict=True, reason="urllib's default user agent is sent, and Groq's firewall blocks it")
def test_requests_name_themselves_instead_of_sending_pythons_default_user_agent(endpoint):
    # Seen live: Groq answered every request with HTTP 403 "error code: 1010", Cloudflare's block
    # on the client's signature, because urllib announces itself as Python-urllib/3.x.
    ep = endpoint(completion(call(intent.SUBMIT_TOOL, SPEC)))
    intent.parse(COMMAND, provider=ep.provider())
    agent = ep.requests[0]["headers"]["User-Agent"]
    assert agent.startswith("starling/") and "Python-urllib" not in agent


def test_reasoning_effort_is_sent_only_when_asked_for(endpoint):
    ep = endpoint(completion(call(intent.SUBMIT_TOOL, SPEC)), completion(call(intent.SUBMIT_TOOL, SPEC)))
    intent.parse(COMMAND, provider=ep.provider())
    assert "reasoning_effort" not in ep.requests[0]["body"]
    low = ep.provider(reasoning_effort="low")
    intent.parse(COMMAND, provider=low)
    assert ep.requests[1]["body"]["reasoning_effort"] == "low"
    assert low.label == "gemini: test-model, reasoning effort low"


def test_reasoning_effort_comes_from_the_environment_and_names_the_result_file(endpoint, monkeypatch, tmp_path,
                                                                                capsys):
    ep = endpoint(completion(call(intent.SUBMIT_TOOL, SPEC)))
    monkeypatch.setenv("STARLING_BASE_URL", ep.base_url)
    monkeypatch.setenv("STARLING_MODEL", "test-model")
    monkeypatch.setenv("STARLING_REASONING_EFFORT", "Low")
    assert providers.resolve().reasoning_effort == "low"

    assert ev.main(["--parser", "llm", "--limit", "1", "--quiet", "--json", str(tmp_path)]) == 0
    assert "parser: openai: test-model, reasoning effort low, first 1 cases only" in capsys.readouterr().out
    (written,) = tmp_path.glob("*.json")
    assert written.name == "openai-test-model-reasoning-effort-low-first-1-cases-only.json"
    assert ep.requests[0]["body"]["reasoning_effort"] == "low"


def test_reasoning_effort_is_refused_for_anthropic_rather_than_silently_ignored(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key")
    monkeypatch.setenv("STARLING_REASONING_EFFORT", "low")
    with pytest.raises(ProviderError, match="only supported for OpenAI-compatible providers"):
        providers.resolve()


def test_no_key_means_no_authorization_header(endpoint):
    ep = endpoint(completion(call(intent.SUBMIT_TOOL, SPEC)))
    intent.parse(COMMAND, provider=ep.provider(api_key=None, name="ollama"))
    assert "Authorization" not in ep.requests[0]["headers"]


def test_portable_schema_strips_at_every_depth_without_touching_the_original():
    original = intent.TOOL_SPECS[0].schema
    before = json.dumps(original)
    assert "additionalProperties" in before
    assert "additionalProperties" not in json.dumps(portable_schema(original))
    assert json.dumps(original) == before


# -------------------------------- the reply --------------------------------
def test_tool_call_becomes_a_validated_spec_with_usage_recorded(endpoint):
    ep = endpoint(completion(call(intent.SUBMIT_TOOL, SPEC), usage=(712, 48)))
    result = intent.parse(COMMAND, provider=ep.provider())
    assert (result.source, result.spec, result.llm_error) == ("llm", DEFAULT_SPEC, None)
    assert result.parsed_by == "gemini: test-model"
    (c,) = result.calls
    assert (c.outcome, c.provider, c.model, c.input_tokens, c.output_tokens, c.stop_reason, c.retries) == \
        ("ok", "gemini", "test-model", 712, 48, "tool_calls", 0)


def test_rejection_is_final(endpoint):
    ep = endpoint(completion(call(intent.REJECT_TOOL, {"reason": "Block 9 does not exist."})))
    with pytest.raises(IntentError, match="command rejected: Block 9 does not exist"):
        intent.parse("sweep block 9", provider=ep.provider())
    assert len(ep.requests) == 1


def test_repair_turn_replays_the_assistant_message_untouched(endpoint):
    duplicated = {"tasks": [SPEC["tasks"][0]] * 2, "standby": []}
    # a provider-specific field on the tool call, like Gemini's thought signature: it must come back intact
    first = call(intent.SUBMIT_TOOL, duplicated, "call_bad", extra_content={"google": {"thought_signature": "sig=="}})
    ep = endpoint(completion(first), completion(call(intent.SUBMIT_TOOL, SPEC, "call_good")))
    result = intent.parse(COMMAND, provider=ep.provider())
    assert result.spec == DEFAULT_SPEC
    assert [(c.attempt, c.outcome) for c in result.calls] == [(0, "schema_invalid"), (1, "ok")]

    messages = ep.requests[1]["body"]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[2]["tool_calls"][0] == first, "replayed exactly as received"
    assert messages[3]["tool_call_id"] == "call_bad" and "duplicate task: sweep at BLK-1" in messages[3]["content"]


def test_arguments_that_are_not_json_are_a_schema_failure_then_a_logged_fallback(endpoint):
    broken = completion(call(intent.SUBMIT_TOOL, '{"tasks": [{"type": "sweep", '))
    ep = endpoint(broken, broken)
    result = intent.parse(COMMAND, provider=ep.provider())
    assert result.source == "rules" and result.parsed_by == "rules parser"
    assert result.llm_error == "schema_invalid: the tool arguments were not valid JSON"
    assert [r["outcome"] for r in llm_log.read()] == ["schema_invalid", "schema_invalid"]


def test_text_only_reply_is_a_recorded_failure(endpoint):
    ep = endpoint(completion(content="Sure, sweeping now!", finish="stop"))
    with pytest.raises(LLMFailure) as exc:
        intent.parse_llm(COMMAND, provider=ep.provider())
    assert exc.value.kind == "no_tool_call" and "stop_reason=stop" in exc.value.detail


def test_unexpected_response_shape_is_an_api_error_not_a_crash(endpoint):
    ep = endpoint({"candidates": []})
    result = intent.parse(COMMAND, provider=ep.provider())
    assert result.source == "rules" and "unexpected response shape" in result.llm_error


# ------------------------------- failures -------------------------------
def test_http_error_body_is_kept_so_the_cause_is_readable(endpoint):
    ep = endpoint((400, {"error": {"code": 400, "message": "Unknown name 'foo' at 'tools[0]'"}}, {}))
    result = intent.parse(COMMAND, provider=ep.provider())
    assert result.source == "rules"
    assert result.llm_error.startswith("api_error: ProviderError: HTTP 400") and "Unknown name" in result.llm_error
    (entry,) = llm_log.read()
    assert entry["outcome"] == "api_error" and entry["provider"] == "gemini" and "HTTP 400" in entry["error"]


def test_rate_limit_is_retried_and_the_retry_is_counted(endpoint):
    waits = []
    ep = endpoint((429, {"error": "slow down"}, {"Retry-After": "7"}), (503, {"error": "busy"}, {}),
                  completion(call(intent.SUBMIT_TOOL, SPEC)))
    result = intent.parse(COMMAND, provider=ep.provider(sleep=waits.append, backoff=2.0))
    assert result.source == "llm" and len(ep.requests) == 3
    assert waits == [7.0, 4.0], "Retry-After when the server gives one, exponential backoff when it does not"
    assert result.calls[0].retries == 2
    assert llm_log.read()[0]["retries"] == 2


def test_persistent_rate_limit_gives_up_and_says_so(endpoint):
    ep = endpoint(*[(429, {"error": "quota exceeded for the day"}, {})] * 3)
    result = intent.parse(COMMAND, provider=ep.provider(max_retries=2))
    assert len(ep.requests) == 3
    assert "HTTP 429" in result.llm_error and "quota exceeded for the day" in result.llm_error


def test_a_provider_built_from_the_environment_waits_through_the_time_module(endpoint, monkeypatch):
    # The eval builds its provider from the environment, so the only way to keep a test from
    # really waiting out the backoff is to patch time.sleep. That has to reach the provider.
    waits = []
    monkeypatch.setattr(providers.time, "sleep", waits.append)
    ep = endpoint((503, {"error": "busy"}, {}), completion(call(intent.SUBMIT_TOOL, SPEC)))
    monkeypatch.setenv("STARLING_BASE_URL", ep.base_url)
    monkeypatch.setenv("STARLING_MODEL", "test-model")
    result = intent.parse(COMMAND, provider=providers.resolve("openai"))
    assert result.source == "llm" and waits == [2.0]


def test_unreachable_endpoint_is_reported():
    dead = OpenAICompatibleProvider("m", "http://127.0.0.1:1/v1", None, name="ollama", timeout=2)
    with pytest.raises(LLMFailure) as exc:
        intent.parse_llm(COMMAND, provider=dead)
    assert exc.value.kind == "api_error" and "could not reach" in exc.value.detail


def test_unknown_model_has_unknown_cost_not_zero(endpoint):
    ep = endpoint(completion(call(intent.SUBMIT_TOOL, SPEC)))
    intent.parse(COMMAND, provider=ep.provider())
    (entry,) = llm_log.read()
    assert entry["cost_usd"] is None and entry["input_tokens"] == 700
    assert "cost             unknown" in llm_log.format_summary(llm_log.summarize([entry]))


# ----------------------------- configuration -----------------------------
def test_nothing_configured_means_rules(monkeypatch):
    assert providers.configured() is None
    assert intent.parse(COMMAND).source == "rules"
    with pytest.raises(ProviderError, match="no model provider is configured"):
        providers.resolve()


def test_gemini_key_selects_gemini_with_its_endpoint_and_default_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    p = providers.resolve()
    assert (p.name, p.model, p.api_key) == ("gemini", providers.GEMINI_DEFAULT_MODEL, "g-key")
    assert p.url == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    monkeypatch.setenv("STARLING_MODEL", "some-other-model")
    assert providers.resolve().model == "some-other-model"


def test_google_api_key_is_accepted_as_an_alias(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "g-key")
    assert providers.configured() == "gemini" and providers.resolve().api_key == "g-key"


def test_anthropic_key_wins_when_both_are_set_unless_told_otherwise(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key")
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    assert providers.configured() == "anthropic"
    monkeypatch.setenv("STARLING_PROVIDER", "gemini")
    assert providers.resolve().name == "gemini"


def test_ollama_needs_a_model_and_no_key(monkeypatch):
    monkeypatch.setenv("STARLING_PROVIDER", "ollama")
    with pytest.raises(ProviderError, match="STARLING_MODEL"):
        providers.resolve()
    monkeypatch.setenv("STARLING_MODEL", "local-model")
    p = providers.resolve()
    assert (p.name, p.model, p.api_key, p.url) == \
        ("ollama", "local-model", None, "http://localhost:11434/v1/chat/completions")


def test_generic_endpoint_needs_a_base_url(monkeypatch):
    monkeypatch.setenv("STARLING_PROVIDER", "openai")
    monkeypatch.setenv("STARLING_MODEL", "m")
    with pytest.raises(ProviderError, match="STARLING_BASE_URL"):
        providers.resolve()
    monkeypatch.setenv("STARLING_BASE_URL", "https://example.test/api/v1/")
    assert providers.resolve().url == "https://example.test/api/v1/chat/completions"


def test_unknown_provider_name_is_an_error(monkeypatch):
    monkeypatch.setenv("STARLING_PROVIDER", "skynet")
    with pytest.raises(ProviderError, match="unknown provider 'skynet'"):
        providers.resolve()
    result = intent.parse(COMMAND)  # the system still runs, on rules, and says why
    assert result.source == "rules" and result.llm_error.startswith("not_configured:")


# ------------------------- end to end from the environment -------------------------
def test_environment_alone_routes_parse_and_the_eval_through_the_endpoint(endpoint, monkeypatch, capsys):
    sweep_all = {"tasks": [{"type": "sweep", "zone": f"BLK-{i}"} for i in (1, 2, 3, 4)], "standby": []}
    ep = endpoint(completion(call(intent.SUBMIT_TOOL, SPEC)),     # intent.parse
                  completion(call(intent.SUBMIT_TOOL, SPEC)),     # eval case 1: canonical-01
                  completion(call(intent.SUBMIT_TOOL, sweep_all)))  # eval case 2: canonical-02
    monkeypatch.setenv("STARLING_BASE_URL", ep.base_url)
    monkeypatch.setenv("STARLING_MODEL", "test-model")
    assert providers.configured() == "openai"
    assert intent.parse(COMMAND).parsed_by == "openai: test-model"

    assert ev.main(["--parser", "llm", "--limit", "2", "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "parser: openai: test-model, first 2 cases only" in out
    assert "PASS  2/2" in out and "model calls      2" in out


def test_eval_explains_how_to_configure_a_model(capsys):
    assert ev.main(["--parser", "llm"]) == 2
    err = capsys.readouterr().err
    assert "GEMINI_API_KEY" in err and "ANTHROPIC_API_KEY" in err and "STARLING_PROVIDER=ollama" in err


@pytest.mark.xfail(strict=True, reason="a refused request is scored as a failed case and the run goes on")
@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_refused_request_stops_the_run_instead_of_failing_every_case(endpoint, monkeypatch, tmp_path, capsys,
                                                                       status):
    # A bad key, a blocked client or a wrong URL fails every case the same way; going on just
    # produces a 0/50 that measures the setup, not the model.
    ep = endpoint(*[(status, {"error": "error code: 1010"}, {})] * 4)
    monkeypatch.setenv("STARLING_BASE_URL", ep.base_url)
    monkeypatch.setenv("STARLING_MODEL", "test-model")
    out = tmp_path / "run.json"
    assert ev.main(["--parser", "llm", "--limit", "4", "--json", str(out), "--quiet"]) == 3
    err = capsys.readouterr().err
    assert len(ep.requests) == 1, "one refusal is enough to know"
    assert f"HTTP {status}" in err and "error code: 1010" in err
    assert "0 of 4 cases are saved" in err and not out.exists()


def test_quota_exhaustion_stops_the_run_instead_of_failing_every_remaining_case(endpoint, monkeypatch, tmp_path,
                                                                                capsys):
    sweep_all = {"tasks": [{"type": "sweep", "zone": f"BLK-{i}"} for i in (1, 2, 3, 4)], "standby": []}
    limited = (429, {"error": {"message": "Quota exceeded for the day"}}, {})
    ep = endpoint(completion(call(intent.SUBMIT_TOOL, SPEC)), completion(call(intent.SUBMIT_TOOL, sweep_all)),
                  *[limited] * 5)
    monkeypatch.setenv("STARLING_BASE_URL", ep.base_url)
    monkeypatch.setenv("STARLING_MODEL", "test-model")
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)  # no real backoff waits in the test
    out = tmp_path / "run.json"

    assert ev.main(["--parser", "llm", "--limit", "4", "--json", str(out), "--quiet"]) == 3
    err = capsys.readouterr().err
    assert "stopped by a rate limit" in err and "Quota exceeded for the day" in err
    assert "2 of 4 cases are saved" in err and "--resume" in err
    assert not out.exists(), "an unfinished run is not written as if it were a result"
    assert len((tmp_path / "run.json.partial").read_text().splitlines()) == 2

    # later, with quota back: only the remaining cases are sent
    thermal = {"tasks": [{"type": "thermal", "zone": "COLLAPSE"}], "standby": []}
    mapping = {"tasks": [{"type": "map", "zone": "CORRIDOR"}], "standby": []}
    later = endpoint(completion(call(intent.SUBMIT_TOOL, thermal)), completion(call(intent.SUBMIT_TOOL, mapping)))
    monkeypatch.setenv("STARLING_BASE_URL", later.base_url)
    assert ev.main(["--parser", "llm", "--limit", "4", "--json", str(out), "--quiet", "--resume"]) == 0
    assert len(later.requests) == 2
    assert json.loads(out.read_text())["summary"]["passed"] == 4
