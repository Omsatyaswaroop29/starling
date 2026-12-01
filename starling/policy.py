"""Escalation policy: the line between recovering autonomously and asking a
human. Allocation decides who *can* take the work; this decides when the system
must stop deciding. The parameters are explicit so the boundary can be audited."""
from __future__ import annotations

from dataclasses import dataclass

from .domain import Drone, DroneState, Task


@dataclass(frozen=True)
class EscalationPolicy:
    # below this many live units the remaining mission is handed to a human
    min_active_units: int = 1
    # whether units held in reserve may be drawn into a recovery auction
    activate_reserve: bool = True

    def fleet_reason(self, drones: list[Drone]) -> str | None:
        """Reason to escalate everything that is left, or None to carry on."""
        alive = sum(1 for d in drones if d.state != DroneState.DOWN)
        if alive < self.min_active_units:
            return f"fleet below minimum viable size ({alive} of {self.min_active_units} required)"
        return None

    @staticmethod
    def capability_reason(task: Task) -> str:
        """Reason attached to a task that no surviving unit was able to bid on."""
        return f"no {task.required_cap.value}-capable unit available"
