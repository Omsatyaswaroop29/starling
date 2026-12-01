"""Execution simulation. In the deployed system each drone runs its own local
copy of this and reports telemetry; the orchestrator never trusts a position it
did not hear. Deterministic so it can be unit-tested."""
from __future__ import annotations
import math
from typing import List

from .domain import Drone, Task, DroneState, TaskStatus, ZONES

SPEED = 6.0
WORK_RATE = 2.2
DRAIN = 0.12
NEAR = 10.0


def _step_toward(d: Drone, tx: float, ty: float) -> None:
    dx, dy = tx - d.x, ty - d.y
    dist = math.hypot(dx, dy)
    if dist < SPEED:
        d.x, d.y = tx, ty
    else:
        d.x += dx / dist * SPEED
        d.y += dy / dist * SPEED


def tick(drones: List[Drone], tasks: List[Task]) -> List[dict]:
    by_task = {t.id: t for t in tasks}
    events: List[dict] = []
    for d in drones:
        if d.state in (DroneState.DOWN, DroneState.STANDBY):
            continue
        if not d.queue:
            d.state = DroneState.IDLE
            continue
        task = by_task.get(d.queue[0])
        if task is None or task.status == TaskStatus.DONE:
            d.queue.pop(0)
            continue
        z = ZONES[task.zone]
        if math.hypot(z.cx - d.x, z.cy - d.y) > NEAR:
            d.state = DroneState.ENROUTE
            task.status = TaskStatus.ACTIVE
            _step_toward(d, z.cx, z.cy)
        else:
            d.state = DroneState.WORKING
            task.status = TaskStatus.ACTIVE
            task.progress = min(100.0, task.progress + WORK_RATE)
            if task.progress >= 100.0:
                task.status = TaskStatus.DONE
                d.queue.pop(0)
                events.append({"type": "complete", "task": task.id, "drone": d.id})
        d.battery = max(0.0, d.battery - DRAIN)
        if d.battery <= 0.0:
            events.append({"type": "depleted", "drone": d.id})
    return events


def mission_phase(tasks: List[Task]) -> str:
    if all(t.status in (TaskStatus.DONE, TaskStatus.ESCALATED) for t in tasks):
        return "escalated" if any(t.status == TaskStatus.ESCALATED for t in tasks) else "complete"
    return "running"
