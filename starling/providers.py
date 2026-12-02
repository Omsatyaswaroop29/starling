"""Model providers for the intent step.

The intent layer speaks one small interface; a provider turns it into a real
API call and turns the answer back into tool calls, a stop reason and token
counts. Two implementations:

  AnthropicProvider         Claude, through the Anthropic SDK, with strict tools.
  OpenAICompatibleProvider  Any endpoint that speaks the OpenAI chat-completions
                            API with tool calling: Gemini (which has a free tier),
                            hosted open-weight models, or a model running on your
                            own machine. Standard library only, no SDK.

Which one is used comes from the environment (see `resolve`):

  STARLING_PROVIDER   anthropic | gemini | ollama | openai   (optional; inferred from the keys below)
  STARLING_MODEL      model id                               (optional for anthropic and gemini)
  STARLING_BASE_URL   endpoint for `openai`, e.g. https://openrouter.ai/api/v1
  STARLING_REASONING_EFFORT   optional, OpenAI-compatible providers only: e.g. minimal | low | medium | high.
                      Thinking models spend seconds reasoning before a tool call; for extraction
                      into a closed schema, less is usually enough. Measure it with the eval.
  ANTHROPIC_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY

A provider never decides anything about the mission. It carries a request and
reports what came back; validation and repair live in intent.py.
"""
from __future__ import annotations

import copy
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

PROVIDER_ENV = "STARLING_PROVIDER"
MODEL_ENV = "STARLING_MODEL"
BASE_URL_ENV = "STARLING_BASE_URL"
EFFORT_ENV = "STARLING_REASONING_EFFORT"

ANTHROPIC_DEFAULT_MODEL = "claude-haiku-5-5"  # extraction into a closed schema is small-model work
GEMINI_DEFAULT_MODEL = "gemini-3.8-flash"     # on Google's free tier when this was written; check yours
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
OLLAMA_BASE_URL = "http://localhost:11434/v1"

MAX_TOKENS = 2048  # Anthropic requires a limit; the spec is tiny, but models think first and that counts
RETRY_STATUSES = (429, 500, 502, 503, 504)
# urllib's default, Python-urllib/3.x, is blocked outright by some endpoints' firewalls
# (Groq's Cloudflare answers 403 "error code: 1010"), so requests say what they are.
USER_AGENT = "starling/0.2.0 (intent eval; Python urllib)"


class ProviderError(RuntimeError):
    """The provider could not be configured, or the call did not produce a usable reply."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema: dict


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: Any   # the parsed arguments; None when the provider sent arguments that were not valid JSON


@dataclass(frozen=True)
class Reply:
    tool_calls: tuple[ToolCall, ...]
    stop_reason: str | None
    input_tokens: int | None
    output_tokens: int | None
    native: Any          # the assistant turn exactly as the provider sent it, for replay on a repair turn
    retries: int = 0     # how many times the HTTP request was retried after a rate limit or server error


# --------------------------------- Anthropic ---------------------------------
class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str | None = None, client=None):
        self.model = model or ANTHROPIC_DEFAULT_MODEL
        self.label = f"anthropic: {self.model}"
        if client is None:
            try:
                import anthropic  # optional dependency
            except ImportError as e:
                raise ProviderError("the anthropic package is not installed "
                                    "(pip install -r requirements-llm.txt)") from e
            try:
                client = anthropic.Anthropic()
            except Exception as e:  # e.g. no API key configured
                raise ProviderError(f"{type(e).__name__}: {e}") from e
        self.client = client

    def user(self, text: str) -> dict:
        return {"role": "user", "content": text}

    def complete(self, system: str, tools: list[ToolSpec], messages: list) -> Reply:
        resp = self.client.messages.create(
            model=self.model, max_tokens=MAX_TOKENS, system=system, messages=messages,
            # strict: the model's tool input is constrained to the schema while it is sampled.
            # tool_choice stays "auto": forcing a tool is a 400 on several current models.
            tools=[{"name": t.name, "description": t.description, "strict": True, "input_schema": t.schema}
                   for t in tools],
            tool_choice={"type": "auto"},
        )
        usage = getattr(resp, "usage", None)
        return Reply(
            tool_calls=tuple(ToolCall(b.id, b.name, b.input) for b in resp.content
                             if getattr(b, "type", None) == "tool_use"),
            stop_reason=getattr(resp, "stop_reason", None),
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            native=resp.content,
        )

    def after(self, reply: Reply, results: dict[str, str]) -> list:
        """The assistant turn replayed, then one error result per tool call."""
        return [
            {"role": "assistant", "content": reply.native},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": call_id, "is_error": True, "content": text}
                for call_id, text in results.items()
            ]},
        ]


# ------------------------------ OpenAI-compatible ------------------------------
def portable_schema(schema: dict) -> dict:
    """The schema without `additionalProperties`, which not every OpenAI-compatible
    endpoint accepts in a tool definition. Nothing is lost: the reply is validated
    afterwards by the same validator as every other spec, which forbids extra keys."""
    def strip(node):
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k != "additionalProperties"}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node
    return strip(copy.deepcopy(schema))


class OpenAICompatibleProvider:
    def __init__(self, model: str, base_url: str, api_key: str | None = None, name: str = "openai",
                 timeout: float = 60.0, max_retries: int = 4, backoff: float = 2.0, sleep=None,
                 reasoning_effort: str | None = None):
        if not model:
            raise ProviderError(f"set {MODEL_ENV} to the model id this endpoint should use")
        self.model, self.name = model, name
        self.reasoning_effort = reasoning_effort or None
        self.label = f"{name}: {model}" + (f", reasoning effort {reasoning_effort}" if reasoning_effort else "")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.timeout, self.max_retries, self.backoff = timeout, max_retries, backoff
        self._sleep = sleep  # None: time.sleep, looked up when waiting so it can be patched

    def user(self, text: str) -> dict:
        return {"role": "user", "content": text}

    def _post(self, body: dict) -> tuple[dict, int]:
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self.api_key:  # a local endpoint needs none
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(body).encode()
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as r:
                    return json.loads(r.read()), attempt
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace").strip()[:600]
                if e.code in RETRY_STATUSES and attempt < self.max_retries:
                    # free tiers are rate limited per minute: wait as told, or back off, then try again
                    wait = self.backoff * (2 ** attempt)
                    retry_after = e.headers.get("Retry-After") if e.headers else None
                    if retry_after and retry_after.replace(".", "", 1).isdigit():
                        wait = min(float(retry_after), 60.0)
                    (self._sleep or time.sleep)(wait)
                    continue
                raise ProviderError(f"HTTP {e.code} from {self.url}: {detail}") from e
            except urllib.error.URLError as e:
                raise ProviderError(f"could not reach {self.url}: {e.reason}") from e
            except json.JSONDecodeError as e:
                raise ProviderError(f"{self.url} did not return JSON") from e
        raise AssertionError("unreachable")  # pragma: no cover

    def complete(self, system: str, tools: list[ToolSpec], messages: list) -> Reply:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "tools": [{"type": "function",
                       "function": {"name": t.name, "description": t.description,
                                    "parameters": portable_schema(t.schema)}} for t in tools],
            "tool_choice": "auto",
        }
        if self.reasoning_effort:  # sent only when asked for: not every endpoint or model accepts it
            body["reasoning_effort"] = self.reasoning_effort
        data, retries = self._post(body)
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"unexpected response shape: {json.dumps(data)[:300]}") from e
        calls = []
        for i, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw = fn.get("arguments")
            try:
                parsed = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                parsed = None
            calls.append(ToolCall(tc.get("id") or f"call_{i}", fn.get("name", ""), parsed))
        usage = data.get("usage") or {}
        return Reply(tuple(calls), choice.get("finish_reason"), usage.get("prompt_tokens"),
                     usage.get("completion_tokens"), native=message, retries=retries)

    def after(self, reply: Reply, results: dict[str, str]) -> list:
        # The assistant message goes back byte for byte. Some providers attach fields to
        # a tool call (Gemini's thought signatures, for one) that must be returned intact.
        return [reply.native, *({"role": "tool", "tool_call_id": call_id, "content": text}
                                for call_id, text in results.items())]


# --------------------------------- configuration ---------------------------------
def configured() -> str | None:
    """Which provider the environment selects, or None if no model is configured."""
    explicit = os.environ.get(PROVIDER_ENV, "").strip().lower()
    if explicit:
        return explicit
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get(BASE_URL_ENV):
        return "openai"
    return None


def resolve(provider: str | None = None, model: str | None = None, client=None):
    """Build the provider to use. `client` is an Anthropic SDK client and implies Anthropic."""
    model = model or os.environ.get(MODEL_ENV) or None
    effort = os.environ.get(EFFORT_ENV, "").strip().lower() or None
    name = "anthropic" if client is not None else (provider or configured() or "").lower()
    if name == "anthropic":
        if effort:
            raise ProviderError(f"{EFFORT_ENV} is only supported for OpenAI-compatible providers")
        return AnthropicProvider(model, client)
    if name == "gemini":
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ProviderError("set GEMINI_API_KEY (a free key from Google AI Studio works)")
        return OpenAICompatibleProvider(model or GEMINI_DEFAULT_MODEL, GEMINI_BASE_URL, key, name="gemini",
                                        reasoning_effort=effort)
    if name == "ollama":
        base = os.environ.get(BASE_URL_ENV) or OLLAMA_BASE_URL
        return OpenAICompatibleProvider(model or "", base, None, name="ollama", reasoning_effort=effort)
    if name == "openai":
        base = os.environ.get(BASE_URL_ENV)
        if not base:
            raise ProviderError(f"set {BASE_URL_ENV} to the endpoint's base URL")
        return OpenAICompatibleProvider(model or "", base, os.environ.get("OPENAI_API_KEY"), name="openai",
                                        reasoning_effort=effort)
    if not name:
        raise ProviderError("no model provider is configured")
    raise ProviderError(f"unknown provider {name!r} (expected anthropic, gemini, ollama or openai)")
