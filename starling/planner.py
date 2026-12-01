"""Deterministic planner: mission spec -> tasks -> allocation, and recovery.

The language model only ever produces the spec. Who does what is decided here
by a CBBA auction (see cbba.py), so every assignment is reproducible and can
be explained from bids. Nothing in this module names a specific unit: roles
come from capabilities, and a reserve unit is just a bidder that sits out the
first auction.
"""
from __future__ import annotations

from collections.abc import Mapping

from .cbba import REWARD, AuctionTask, Bidder, cbba
from .domain import TASK_CAP, ZONES, Drone, DroneState, Task, TaskStatus, Zone
from .policy import EscalationPolicy
from .spec import MissionSpec, SpecContext, context_for, validate_spec


def world_context(drones: list[Drone], zones: Mapping[str, Zone] = ZONES) -> SpecContext:
    """What a spec may refer to in this world: its zones (minus staging areas) and its units."""
    return context_for(
        zones=(z.id for z in zones.values() if z.kind != "staging"),
        units=(d.id for d in drones),
    )


def build_tasks(spec: MissionSpec) -> list[Task]:
    return [
        Task(id=f"T{i}", type=t.type, zone=t.zone, required_cap=TASK_CAP[t.type])
        for i, t in enumerate(spec.tasks, start=1)
    ]


def bidders(drones: list[Drone], include_standby: bool = False) -> list[Bidder]:
    """Units allowed to bid: alive, and (unless asked otherwise) not held in reserve."""
    return [
        Bidder(d.id, d.caps, d.x, d.y)
        for d in drones
        if d.state != DroneState.DOWN and (include_standby or d.state != DroneState.STANDBY)
    ]


def auction_tasks(tasks: list[Task], zones: Mapping[str, Zone] = ZONES) -> list[AuctionTask]:
    return [
        AuctionTask(t.id, t.required_cap, zones[t.zone].cx, zones[t.zone].cy, REWARD[t.required_cap])
        for t in tasks
        if t.status != TaskStatus.DONE
    ]


def plan(spec: MissionSpec | dict | str, drones: list[Drone],
         zones: Mapping[str, Zone] = ZONES) -> list[Task]:
    """Allocate a fresh mission. Mutates the drones' queues; returns the tasks.

    The spec is validated against this fleet and these zones first; an invalid
    one raises SpecError and nothing is planned. Units on standby are held out
    of the auction as a reserve. A task that no active unit is capable of is
    escalated up front."""
    spec = validate_spec(spec, world_context(drones, zones))
    standby = set(spec.standby)
    for d in drones:
        d.state = DroneState.STANDBY if d.id in standby else DroneState.IDLE
        d.queue = []
    tasks = build_tasks(spec)
    assignment, path = cbba(bidders(drones), auction_tasks(tasks, zones))
    by_drone = {d.id: d for d in drones}
    for unit_id, ordered in path.items():
        by_drone[unit_id].queue = list(ordered)
    for t in tasks:
        winner = assignment.get(t.id)
        t.assigned_to = winner
        t.status = TaskStatus.QUEUED if winner else TaskStatus.ESCALATED
    return tasks


def reallocate(
    drones: list[Drone],
    tasks: list[Task],
    lost_id: str,
    policy: EscalationPolicy | None = None,
    reason: str = "heartbeat timeout",
    zones: Mapping[str, Zone] = ZONES,
) -> list[dict]:
    """A unit is gone: re-auction the unfinished work over the survivors.

    Recovery is the same auction run on a smaller fleet, so it inherits
    conflict-freedom and capability gating. Tasks a survivor has already
    started stay where they are, with their progress. The escalation policy decides what
    the system may not settle on its own. Returns a structured event list:
      {"type": "fault", "drone", "reason"}
      {"type": "reallocate", "task", "to", "reserve"}
      {"type": "escalate", "task", "reason"}
    """
    policy = policy or EscalationPolicy()
    events: list[dict] = []
    lost = next((d for d in drones if d.id == lost_id), None)
    if lost is None or lost.state == DroneState.DOWN:
        return events
    lost.state = DroneState.DOWN
    lost.queue = []
    events.append({"type": "fault", "drone": lost_id, "reason": reason})

    survivors = [d for d in drones if d.state != DroneState.DOWN]
    alive = {d.id for d in survivors}
    incomplete = [t for t in tasks if t.status != TaskStatus.DONE]
    for t in incomplete:
        if t.assigned_to == lost_id:
            t.progress = 0.0  # whatever the lost unit had done on it went with the unit

    fleet_reason = policy.fleet_reason(survivors)
    if fleet_reason:
        for d in survivors:
            d.queue = []
        for t in incomplete:
            if t.status != TaskStatus.ESCALATED:
                events.append({"type": "escalate", "task": t.id, "reason": fleet_reason})
            t.status, t.assigned_to = TaskStatus.ESCALATED, None
        return events

    # A survivor keeps the task it has already started: re-planning must respect
    # what the fleet is committed to. Only the rest goes back to auction.
    committed = {t.id: t.assigned_to for t in incomplete
                 if t.progress > 0 and t.assigned_to in alive}
    open_tasks = [t for t in incomplete if t.id not in committed]

    reserve_ids = {d.id for d in survivors if d.state == DroneState.STANDBY}
    assignment, path = cbba(
        bidders(survivors, include_standby=policy.activate_reserve),
        auction_tasks(open_tasks, zones),
    )
    for d in survivors:
        held = [tid for tid, owner in committed.items() if owner == d.id]
        d.queue = held + list(path.get(d.id, []))
        if d.queue and d.state == DroneState.STANDBY:
            d.state = DroneState.IDLE  # the auction drew the reserve in
    for t in open_tasks:
        winner = assignment.get(t.id)
        if winner is None:
            if t.status != TaskStatus.ESCALATED:
                events.append({"type": "escalate", "task": t.id,
                               "reason": policy.capability_reason(t)})
            t.status, t.assigned_to = TaskStatus.ESCALATED, None
        elif winner != t.assigned_to or t.status == TaskStatus.ESCALATED:
            t.assigned_to, t.status = winner, TaskStatus.QUEUED
            events.append({"type": "reallocate", "task": t.id, "to": winner,
                           "reserve": winner in reserve_ids})
    return events
