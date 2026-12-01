"""Escalation policy: the decision boundary between autonomous self-recovery
and asking a human. This is the governance layer - the part that knows when
NOT to act on its own. Parameters are explicit so the boundary is auditable."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional

from .domain import Drone, DroneState, Task


@dataclass
class Decision:
    action: str  # "reallocate" | "escalate"
    drone_id: Optional[str] = None
    reason: Optional[str] = None
    reserve_activated: bool = False


class EscalationPolicy:
    def __init__(self, prefer_reserve: bool = True, min_active_units: int = 1):
        self.prefer_reserve = prefer_reserve
        self.min_active_units = min_active_units

    @staticmethod
    def active_count(drones: List[Drone]) -> int:
        return sum(1 for d in drones if d.state != DroneState.DOWN)

    def decide(self, task: Task, drones: List[Drone]) -> Decision:
        """Given a stranded task and the surviving fleet, decide what to do."""
        capable = [d for d in drones if d.state != DroneState.DOWN and task.required_cap in d.caps]
        if not capable:
            return Decision("escalate", reason=f"no {task.required_cap.value}-capable unit available")
        if self.active_count(drones) < self.min_active_units:
            return Decision("escalate", reason="fleet below minimum viable size")

        def rank(d: Drone):
            reserve_first = 0 if (self.prefer_reserve and d.state == DroneState.STANDBY) else 1
            return (reserve_first, len(d.queue), d.id)

        pick = sorted(capable, key=rank)[0]
        return Decision("reallocate", drone_id=pick.id, reserve_activated=(pick.state == DroneState.STANDBY))
