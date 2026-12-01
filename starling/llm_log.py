"""Append-only JSONL log of every model call: latency, tokens, cost, outcome.

One line per request to the model, written whether the call succeeded or not.
A parse that needed a repair turn produces two lines sharing a parse_id.

    python -m starling.llm_log                 # summary of logs/llm_calls.jsonl
    python -m starling.llm_log --path FILE     # summary of another log
    python -m starling.llm_log --tail 5        # last five records

Set STARLING_LLM_LOG to a path to move the log, or to "off" to disable it.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from datetime import datetime, timezone
from pathlib import Path

LOG_ENV = "STARLING_LLM_LOG"
DEFAULT_PATH = "logs/llm_calls.jsonl"

# USD per million tokens (input, output), from
# https://platform.claude.com/docs/en/about-claude/pricing as read on 2026-12-01.
# Prices change: override with STARLING_PRICE_IN / STARLING_PRICE_OUT rather than trusting this table.
# The Haiku 5.5 row is the rate for prompts up to 100,000 tokens; intent prompts are a few hundred.
PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5-2": (8.00, 40.00),
}

# the model did what it was asked: produced a valid spec, or declined a command it should decline
SUCCESS_OUTCOMES = ("ok", "rejected")


def log_path() -> Path | None:
    """Where calls are logged, or None when logging is switched off."""
    raw = os.environ.get(LOG_ENV, DEFAULT_PATH)
    return None if raw.strip().lower() in ("", "off", "none", "0") else Path(raw)


def price_for(model: str) -> tuple[float, float] | None:
    env_in, env_out = os.environ.get("STARLING_PRICE_IN"), os.environ.get("STARLING_PRICE_OUT")
    if env_in and env_out:
        return float(env_in), float(env_out)
    return PRICES_USD_PER_MTOK.get(model)


def cost_usd(model: str, input_tokens: int | None, output_tokens: int | None) -> float | None:
    """Cost of one call, or None when the price or the token counts are unknown.
    Unknown is reported as unknown, never as zero."""
    price = price_for(model)
    if price is None or input_tokens is None or output_tokens is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


def record(call, command: str, parse_id: str, path: Path | None = None) -> dict | None:
    """Append one call to the log and return the record. `call` is an intent.LLMCall."""
    path = path or log_path()
    if path is None:
        return None
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "parse_id": parse_id,
        **dataclasses.asdict(call),
        "latency_ms": round(call.latency_ms, 1),
        "cost_usd": cost_usd(call.model, call.input_tokens, call.output_tokens),
        "command": command,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read(path: Path | None = None) -> list[dict]:
    path = path or log_path()
    if path is None or not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile; None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * q // 100))  # ceil without importing math
    return ordered[int(rank) - 1]


def summarize(records: list[dict]) -> dict:
    outcomes: dict[str, int] = {}
    for r in records:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    failures = sum(n for o, n in outcomes.items() if o not in SUCCESS_OUTCOMES)
    latencies = [r["latency_ms"] for r in records]
    priced = [r["cost_usd"] for r in records if r.get("cost_usd") is not None]
    return {
        "calls": len(records),
        "parses": len({r["parse_id"] for r in records}),
        "repair_turns": sum(1 for r in records if r.get("attempt", 0) > 0),
        "outcomes": dict(sorted(outcomes.items())),
        "failures": failures,
        "failure_rate_pct": 100 * failures / len(records) if records else None,
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
        "input_tokens": sum(r.get("input_tokens") or 0 for r in records),
        "output_tokens": sum(r.get("output_tokens") or 0 for r in records),
        "cost_usd": sum(priced) if priced else None,
        "calls_without_a_price": len(records) - len(priced),
        "models": sorted({r["model"] for r in records}),
    }


def format_summary(s: dict) -> str:
    if not s["calls"]:
        return "no model calls logged"

    def ms(v):
        return "n/a" if v is None else f"{v:.0f} ms"

    cost = "unknown" if s["cost_usd"] is None else f"${s['cost_usd']:.6f}"
    lines = [
        f"model calls      {s['calls']}  ({s['parses']} parses, {s['repair_turns']} repair turns)",
        f"models           {', '.join(s['models'])}",
        "outcomes         " + "  ".join(f"{k}={v}" for k, v in s["outcomes"].items()),
        f"failures         {s['failures']}  ({s['failure_rate_pct']:.1f}% of calls)",
        f"latency          p50 {ms(s['latency_ms_p50'])}   p95 {ms(s['latency_ms_p95'])}",
        f"tokens           {s['input_tokens']} in   {s['output_tokens']} out",
        f"cost             {cost}",
    ]
    if s["calls_without_a_price"]:
        unpriced = s["calls_without_a_price"]
        lines.append(f"                 ({unpriced} calls had no price or no usage and are not costed)")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarise the STARLING model-call log.")
    ap.add_argument("--path", type=Path, help=f"log file (default: ${LOG_ENV} or {DEFAULT_PATH})")
    ap.add_argument("--tail", type=int, metavar="N", help="print the last N records instead of the summary")
    args = ap.parse_args()
    records = read(args.path)
    if args.tail:
        for r in records[-args.tail:]:
            print(json.dumps(r, ensure_ascii=False))
    else:
        print(format_summary(summarize(records)))


if __name__ == "__main__":
    main()
