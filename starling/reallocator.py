"""Reallocation: what happens the moment a unit drops. Pulls the lost unit's
incomplete work and, per the escalation policy, either redistributes it to the
surviving fleet or escalates it. Returns a structured event stream."""
from __future__ import annotations

from .domain import Drone, DroneState, Task, TaskStatus
from .policy import EscalationPolicy


def handle_loss(
    drones: list[Drone],
    tasks: list[Task],
    lost_id: str,
    policy: EscalationPolicy | None = None,
    reason: str = "heartbeat timeout",
) -> list[dict]:
    policy = policy or EscalationPolicy()
    by_drone = {d.id: d for d in drones}
    by_task = {t.id: t for t in tasks}

    lost = by_drone.get(lost_id)
    events: list[dict] = []
    if lost is None or lost.state == DroneState.DOWN:
        return events

    stranded = [by_task[tid] for tid in lost.queue if tid in by_task]
    lost.queue = []
    lost.state = DroneState.DOWN
    events.append({"type": "fault", "drone": lost_id, "reason": reason})

    survivors = [d for d in drones if d.id != lost_id]
    for task in stranded:
        if task.status == TaskStatus.DONE:
            continue
        task.progress = 0.0
        decision = policy.decide(task, survivors)
        if decision.action == "reallocate":
            target = by_drone[decision.drone_id]
            if target.state == DroneState.STANDBY:
                target.state = DroneState.IDLE  # reserve activated
            target.queue.append(task.id)
            task.assigned_to = target.id
            task.status = TaskStatus.QUEUED
            events.append({
                "type": "reallocate",
                "task": task.id,
                "to": target.id,
                "reserve": decision.reserve_activated,
            })
        else:
            task.status = TaskStatus.ESCALATED
            task.assigned_to = None
            events.append({"type": "escalate", "task": task.id, "reason": decision.reason})

    return events
