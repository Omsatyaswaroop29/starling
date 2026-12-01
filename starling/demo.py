"""The whole loop in one process, in about a second. No network, no API key.

    python -m starling.demo                          # default command, two injected losses
    python -m starling.demo --no-faults              # clean run
    python -m starling.demo --lose CHARLIE@20        # choose the losses (unit@seconds, repeatable)
    python -m starling.demo --nl "map the corridor"  # your own command

command -> spec (validated) -> CBBA auction -> simulated execution; a lost unit
triggers a re-auction, and work no surviving unit is capable of is escalated to
a human instead of being dropped or guessed at.

The fleet is simulated: units are points moving on a 2-D map. The planning,
recovery and escalation code is the same code the gRPC orchestrator runs.
"""
from __future__ import annotations

import argparse
import os
import sys

from . import intent, world
from .domain import DroneState, TaskStatus, default_fleet
from .planner import plan, reallocate
from .spec import SpecError

TICK_SECONDS = 0.4   # simulated time per step; matches the agents' heartbeat interval
MAX_TICKS = 5000
DEFAULT_COMMAND = ("Sweep the four blocks, run thermal over the collapse, map the corridor, "
                   "keep one on standby.")
DEFAULT_LOSSES = ["BRAVO@6", "DELTA@40"]


def _parse_losses(items: list[str], unit_ids: list[str]) -> dict[int, list[str]]:
    by_tick: dict[int, list[str]] = {}
    for item in items:
        unit, _, at = item.partition("@")
        unit = unit.strip().upper()
        try:
            seconds = float(at)
        except ValueError:
            sys.exit(f"--lose expects UNIT@SECONDS, got {item!r}")
        if unit not in unit_ids:
            sys.exit(f"--lose: unknown unit {unit!r} (valid: {', '.join(unit_ids)})")
        by_tick.setdefault(round(seconds / TICK_SECONDS), []).append(unit)
    return by_tick


def run(command: str = DEFAULT_COMMAND, losses: list[str] | None = None, out=print) -> dict:
    """Run one simulated mission and narrate it through `out`. Returns a summary."""
    fleet = default_fleet()
    loss_at = _parse_losses(DEFAULT_LOSSES if losses is None else losses, [d.id for d in fleet])

    out("STARLING demo  ·  simulated fleet, single process\n")
    out(f'command    "{command}"')
    try:
        result = intent.parse(command)
        tasks = plan(result.spec, fleet)
    except (intent.IntentError, SpecError) as e:
        out(f"REFUSED    {e}")
        out("           nothing was planned; the operator is asked to rephrase")
        return {"phase": "refused", "reason": str(e)}

    if result.llm_error:
        out(f"           model call failed ({result.llm_error}); the rules parser took over")
    who = "Claude" if result.source == "llm" else "rules parser"
    keyless = result.source == "rules" and not os.environ.get("ANTHROPIC_API_KEY")
    hint = "  (set ANTHROPIC_API_KEY to use Claude)" if keyless else ""
    out(f"parsed by  {who}{hint}")
    reserve = ", ".join(result.spec.standby) or "none"
    out(f"spec       {len(tasks)} tasks, reserve: {reserve}  [schema-validated]\n")

    label = {t.id: f"{t.id} {t.type}@{t.zone}" for t in tasks}
    out("plan  (CBBA auction; no unit is named in the planner)")
    for d in fleet:
        if d.state == DroneState.STANDBY:
            out(f"  {d.id:<8} held in reserve")
        else:
            out(f"  {d.id:<8} " + ("  ->  ".join(label[t] for t in d.queue) or "(no work won)"))
    for t in tasks:
        if t.status == TaskStatus.ESCALATED:
            out(f"  ESCALATED up front: {label[t.id]} (no capable active unit)")
    out("")

    def stamp(tick: int) -> str:
        return f"t+{tick * TICK_SECONDS:6.1f}s"

    escalations: list[str] = []
    out(f"{stamp(0)}  mission start")
    tick = 0
    for tick in range(1, MAX_TICKS + 1):
        for unit in loss_at.get(tick, []):
            events = reallocate(fleet, tasks, unit, reason="injected fault")
            if not events:
                continue
            alive = sum(1 for d in fleet if d.state != DroneState.DOWN)
            out(f"{stamp(tick)}  LOST {unit}  ->  re-auction over {alive} surviving unit{'s' * (alive != 1)}")
            for e in events:
                if e["type"] == "reallocate":
                    note = "  (reserve activated)" if e["reserve"] else ""
                    out(f"            {label[e['task']]}  ->  {e['to']}{note}")
                elif e["type"] == "escalate":
                    escalations.append(f"{label[e['task']]}: {e['reason']}")
                    out(f"            {label[e['task']]}  ->  ESCALATED TO HUMAN: {e['reason']}")
            if len(events) == 1:
                out("            it held no unfinished work; nothing to move")
        for e in world.tick(fleet, tasks):
            if e["type"] == "complete":
                out(f"{stamp(tick)}  DONE {label[e['task']]} by {e['drone']}")
        if world.mission_phase(tasks) != "running":
            break

    phase = world.mission_phase(tasks)
    done = sum(1 for t in tasks if t.status == TaskStatus.DONE)
    out(f"{stamp(tick)}  mission ended\n")
    out(f"result     {done}/{len(tasks)} tasks done, {len(escalations)} escalated")
    for line in escalations:
        out(f"           needs a human decision: {line}")
    if phase == "complete":
        out("           every task completed without human intervention")
    return {"phase": phase, "done": done, "tasks": len(tasks), "escalations": escalations,
            "seconds": tick * TICK_SECONDS, "source": result.source}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one simulated STARLING mission in a single process.")
    ap.add_argument("--nl", default=DEFAULT_COMMAND, help="natural-language mission command")
    ap.add_argument("--lose", action="append", metavar="UNIT@SECONDS",
                    help=f"lose a unit at a simulated time; repeatable (default: {' '.join(DEFAULT_LOSSES)})")
    ap.add_argument("--no-faults", action="store_true", help="run without losing any unit")
    args = ap.parse_args(argv)
    losses = [] if args.no_faults else args.lose
    summary = run(args.nl, losses)
    return 2 if summary["phase"] == "refused" else 0


if __name__ == "__main__":
    sys.exit(main())
