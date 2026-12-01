"""Pure domain model. No transport, no I/O - unit-testable in isolation."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List


class Capability(str, Enum):
    SWEEP = "sweep"
    THERMAL = "thermal"
    MAP = "map"


class TaskStatus(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    ACTIVE = "active"
    DONE = "done"
    ESCALATED = "escalated"


class DroneState(str, Enum):
    IDLE = "idle"
    STANDBY = "standby"
    ENROUTE = "enroute"
    WORKING = "working"
    DOWN = "down"


TASK_CAP = {"sweep": Capability.SWEEP, "thermal": Capability.THERMAL, "map": Capability.MAP}


@dataclass(frozen=True)
class Zone:
    id: str
    kind: str
    cx: float
    cy: float
    label: str


ZONES = {
    "BLK-1": Zone("BLK-1", "block", 210, 180, "Block 1"),
    "BLK-2": Zone("BLK-2", "block", 430, 180, "Block 2"),
    "BLK-3": Zone("BLK-3", "block", 210, 340, "Block 3"),
    "BLK-4": Zone("BLK-4", "block", 430, 340, "Block 4"),
    "COLLAPSE": Zone("COLLAPSE", "hazard", 660, 200, "W 54th collapse"),
    "CORRIDOR": Zone("CORRIDOR", "area", 735, 365, "W 53rd-55th"),
    "STAGING": Zone("STAGING", "staging", 320, 560, "Staging"),
}


@dataclass
class Task:
    id: str
    type: str
    zone: str
    required_cap: Capability
    status: TaskStatus = TaskStatus.PENDING
    assigned_to: Optional[str] = None
    progress: float = 0.0


@dataclass
class Drone:
    id: str
    caps: frozenset
    state: DroneState = DroneState.IDLE
    queue: List[str] = field(default_factory=list)
    battery: float = 100.0
    x: float = 320.0
    y: float = 545.0

    def can(self, cap: Capability) -> bool:
        return cap in self.caps


# id, capabilities, home (x, y)
DRONE_DEFS = [
    ("ALPHA", {Capability.SWEEP, Capability.MAP}, (230, 545)),
    ("BRAVO", {Capability.SWEEP, Capability.MAP, Capability.THERMAL}, (300, 545)),
    ("CHARLIE", {Capability.SWEEP, Capability.MAP}, (370, 545)),
    ("DELTA", {Capability.SWEEP, Capability.MAP, Capability.THERMAL}, (440, 545)),
]


def default_fleet() -> List[Drone]:
    return [Drone(id=i, caps=frozenset(c), x=p[0], y=p[1]) for (i, c, p) in DRONE_DEFS]
