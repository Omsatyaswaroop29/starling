"""Intent layer. The model's only job is natural language -> structured spec.
A deterministic keyword fallback keeps the system runnable with no network/key,
and guarantees the planner always receives a valid spec."""
from __future__ import annotations
import json
import os
import re
from typing import Optional

from .planner import DEFAULT_SPEC

_SYSTEM = (
    "You convert a natural-language drone mission command into JSON. Output ONLY "
    "valid JSON, no prose. Schema: "
    '{"tasks":[{"type":"sweep|thermal|map","zone":"ZONE_ID"}],"standby":["DRONE_ID"]}. '
    "Valid ZONE_IDs: BLK-1, BLK-2, BLK-3, BLK-4, COLLAPSE, CORRIDOR. "
    "Valid DRONE_IDs: ALPHA, BRAVO, CHARLIE, DELTA. "
    "'sweep the blocks' with no count => one sweep per BLK-1..BLK-4. "
    "'thermal'/'heat'/'collapse' => one thermal at COLLAPSE. "
    "'map'/'survey'/'corridor' => one map at CORRIDOR. "
    "'standby'/'reserve' => DELTA in standby."
)


def fallback_parse(command: str) -> dict:
    c = command.lower()
    tasks = []
    if re.search(r"sweep|block|search", c):
        tasks += [{"type": "sweep", "zone": z} for z in ("BLK-1", "BLK-2", "BLK-3", "BLK-4")]
    if re.search(r"thermal|heat|collapse|fire", c):
        tasks.append({"type": "thermal", "zone": "COLLAPSE"})
    if re.search(r"map|survey|corridor", c):
        tasks.append({"type": "map", "zone": "CORRIDOR"})
    if not tasks:
        return dict(DEFAULT_SPEC)
    standby = ["DELTA"] if re.search(r"standby|reserve|hold", c) else []
    return {"tasks": tasks, "standby": standby}


def parse(command: str, use_llm: Optional[bool] = None) -> dict:
    """Return a mission spec. Uses Claude if a key is present and the SDK is
    installed; otherwise falls back deterministically."""
    if use_llm is None:
        use_llm = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if not use_llm:
        return fallback_parse(command)
    try:
        import anthropic  # optional dependency
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1000,
            system=_SYSTEM,
            messages=[{"role": "user", "content": command}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        spec = json.loads(text.replace("```json", "").replace("```", "").strip())
        if not spec.get("tasks"):
            raise ValueError("empty spec")
        return spec
    except Exception:
        return fallback_parse(command)
