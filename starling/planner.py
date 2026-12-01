"""Deterministic planner. The LLM produces intent (the spec); allocation is
deterministic and explainable here - never delegated to the model."""
from __future__ import annotations
from typing import Dict, List

from .domain import Task, Drone, DroneState, TaskStatus, Capability, TASK_CAP

DEFAULT_SPEC = {
    "tasks": [
        {"type": "sweep", "zone": "BLK-1"},
        {"type": "sweep", "zone": "BLK-2"},
        {"type": "sweep", "zone": "BLK-3"},
        {"type": "sweep", "zone": "BLK-4"},
        {"type": "thermal", "zone": "COLLAPSE"},
        {"type": "map", "zone": "CORRIDOR"},
    ],
    "standby": ["DELTA"],
}


def build_tasks(spec: dict) -> List[Task]:
    out = []
    for i, t in enumerate(spec["tasks"], start=1):
        out.append(Task(id=f"T{i}", type=t["type"], zone=t["zone"], required_cap=TASK_CAP[t["type"]]))
    return out


def allocate(spec: dict, drones: List[Drone]) -> List[Task]:
    """Assign tasks to drone queues by capability. Mutates drones; returns tasks.

    Policy: thermal -> a dedicated thermal unit (prefer BRAVO); map -> a free
    mapper (prefer CHARLIE); sweeps -> round-robin across free sweepers. Any
    task with no capable, non-reserved unit is marked ESCALATED up front."""
    standby = set(spec.get("standby", []))
    by_id: Dict[str, Drone] = {d.id: d for d in drones}
    for d in drones:
        d.state = DroneState.STANDBY if d.id in standby else DroneState.IDLE
        d.queue = []

    tasks = build_tasks(spec)
    by_task = {t.id: t for t in tasks}

    def available(cap: Capability) -> List[Drone]:
        return [d for d in drones if d.state != DroneState.STANDBY and cap in d.caps]

    def assign(task: Task, drone: Drone) -> None:
        task.assigned_to = drone.id
        task.status = TaskStatus.QUEUED
        drone.queue.append(task.id)

    def holds_thermal(d: Drone) -> bool:
        return any(by_task[q].required_cap == Capability.THERMAL for q in d.queue)

    # thermal first - it is the scarcest capability
    for t in [x for x in tasks if x.required_cap == Capability.THERMAL]:
        pool = available(Capability.THERMAL)
        pick = by_id["BRAVO"] if ("BRAVO" in by_id and by_id["BRAVO"] in pool) else (pool[0] if pool else None)
        if pick:
            assign(t, pick)
        else:
            t.status = TaskStatus.ESCALATED

    # map next - keep thermal units free where possible
    for t in [x for x in tasks if x.required_cap == Capability.MAP]:
        pool = [d for d in available(Capability.MAP) if not holds_thermal(d)]
        if "CHARLIE" in by_id and by_id["CHARLIE"] in pool:
            pick = by_id["CHARLIE"]
        elif pool:
            pick = pool[0]
        else:
            any_mapper = available(Capability.MAP)
            pick = any_mapper[0] if any_mapper else None
        if pick:
            assign(t, pick)
        else:
            t.status = TaskStatus.ESCALATED

    # sweeps - round-robin across sweepers not reserved for thermal
    sweepers = [d for d in available(Capability.SWEEP) if not holds_thermal(d)]
    i = 0
    for t in [x for x in tasks if x.required_cap == Capability.SWEEP]:
        pool = sweepers if sweepers else available(Capability.SWEEP)
        if pool:
            assign(t, pool[i % len(pool)])
            i += 1
        else:
            t.status = TaskStatus.ESCALATED

    return tasks
