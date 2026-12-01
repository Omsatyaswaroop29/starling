"""Record one simulated mission and write it as an animated page you can open.

    python -m starling.replay                       # default mission, two losses -> replay.html
    python -m starling.replay --no-faults -o clean.html
    python -m starling.replay --lose CHARLIE@20 --nl "sweep the blocks and map the corridor"

The page is the dashboard itself, playing back recorded frames instead of polling
a live orchestrator: the units fly their routes, a lost unit drops out, work is
re-auctioned, and anything nobody can do lands in "Needs a person". It is one
self-contained file with no scripts or data loaded from anywhere else.

The recording comes from the same planner, recovery and simulation code as the
demo and the orchestrator. Nothing in it is drawn by hand.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import demo
from .domain import ZONES

PAGE = Path(__file__).resolve().parent.parent / "web" / "static" / "index.html"
MARKER = "<!-- replay-data -->"


def record(command: str = demo.DEFAULT_COMMAND, losses: list[str] | None = None) -> dict:
    """Run one mission and return everything needed to play it back.

    frames[i] is the world after i simulation steps: per unit [x, y, state, battery,
    current task id], per task [status, progress, assigned unit id]. A refused
    command returns {"refused": reason} and no frames."""
    frames: list[dict] = []
    events: list[dict] = []
    meta: dict = {}

    def on_tick(tick, fleet, tasks):
        if not meta:
            meta["units"] = [{"id": d.id, "caps": sorted(c.value for c in d.caps)} for d in fleet]
            meta["tasks"] = [{"id": t.id, "type": t.type, "zone": t.zone} for t in tasks]
        frames.append({
            "u": [[round(d.x, 1), round(d.y, 1), d.state.value, round(d.battery, 1), d.queue[0] if d.queue else ""]
                  for d in fleet],
            "k": [[t.status.value, round(t.progress, 1), t.assigned_to or ""] for t in tasks],
        })

    def on_event(tick, kind, text):
        events.append({"t": round(tick * demo.TICK_SECONDS, 1), "kind": kind, "text": text})

    summary = demo.run(command, losses, out=lambda line: None, on_tick=on_tick, on_event=on_event)
    if summary["phase"] == "refused":
        return {"refused": summary["reason"], "command": command}
    return {
        "command": command,
        "parsed_by": summary["parsed_by"],
        "tick_seconds": demo.TICK_SECONDS,
        "zones": [{"id": z.id, "kind": z.kind, "x": z.cx, "y": z.cy, "label": z.label} for z in ZONES.values()],
        **meta,
        "frames": frames,
        "events": events,
        "result": {"phase": summary["phase"], "done": summary["done"], "tasks": summary["tasks"],
                   "seconds": round(summary["seconds"], 1)},
    }


def build_html(recording: dict, page: Path = PAGE) -> str:
    """The dashboard page with the recording embedded, so it plays back instead of polling."""
    template = page.read_text(encoding="utf-8")
    if MARKER not in template:
        raise ValueError(f"{page} has no {MARKER} marker to put the recording at")
    # No "<" may appear inside the script element: a command containing "</script>" would end it, and
    # "<!--" followed by "<script" changes how the rest is parsed. \u003c is the same character to JSON.
    data = json.dumps(recording, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace(MARKER, f"<script>window.STARLING_REPLAY = {data};</script>", 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record a simulated mission as an animated, self-contained page.")
    ap.add_argument("-o", "--out", type=Path, default=Path("replay.html"))
    ap.add_argument("--nl", default=demo.DEFAULT_COMMAND, help="natural-language mission command")
    ap.add_argument("--lose", action="append", metavar="UNIT@SECONDS",
                    help=f"lose a unit at a simulated time; repeatable (default: {' '.join(demo.DEFAULT_LOSSES)})")
    ap.add_argument("--no-faults", action="store_true", help="record a run in which no unit is lost")
    args = ap.parse_args(argv)
    recording = record(args.nl, [] if args.no_faults else args.lose)
    if "refused" in recording:
        print(f"nothing to replay: the command was refused ({recording['refused']})", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_html(recording), encoding="utf-8")
    r = recording["result"]
    print(f"wrote {args.out}: {len(recording['frames'])} frames, {r['seconds']:.1f} simulated seconds, "
          f"{r['done']} of {r['tasks']} tasks done. Open it in a browser.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
