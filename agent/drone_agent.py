"""Drone agent process. Each is an independent unit: it registers, then
heartbeats its telemetry and executes whatever queue the orchestrator hands
back. Kill the process (Ctrl-C) or let its battery hit zero to simulate a real
loss - the orchestrator detects the missing heartbeat and recovers.

Run one per unit, from the repo root after `make proto`:
    python -m agent.drone_agent ALPHA
    python -m agent.drone_agent BRAVO
    ...
"""
from __future__ import annotations
import math
import sys
import time

import grpc
import mission_pb2 as pb
import mission_pb2_grpc as rpc

from starling.domain import DRONE_DEFS, ZONES, Capability

HEARTBEAT_INTERVAL = 0.4
SPEED = 6.0
WORK_RATE = 2.2
DRAIN = 0.12
NEAR = 10.0

CAPS = {d[0]: {c.value for c in d[1]} for d in DRONE_DEFS}
HOME = {d[0]: d[2] for d in DRONE_DEFS}


class Agent:
    def __init__(self, drone_id: str, addr: str = "localhost:50051"):
        self.id = drone_id
        self.caps = CAPS[drone_id]
        self.x, self.y = HOME[drone_id]
        self.battery = 100.0
        self.queue = []          # [(task_id, type, zone)]
        self.progress = 0.0
        self.state = "idle"
        self.channel = grpc.insecure_channel(addr)
        self.stub = rpc.OrchestratorStub(self.channel)

    def _step_toward(self, tx, ty):
        dx, dy = tx - self.x, ty - self.y
        dist = math.hypot(dx, dy)
        if dist < SPEED:
            self.x, self.y = tx, ty
            return True
        self.x += dx / dist * SPEED
        self.y += dy / dist * SPEED
        return False

    def _execute_local(self):
        """Advance the head task one tick; return (current_task, progress)."""
        if not self.queue:
            self.state = "idle"
            return "", -1.0
        task_id, _type, zone = self.queue[0]
        z = ZONES[zone]
        if math.hypot(z.cx - self.x, z.cy - self.y) > NEAR:
            self.state = "enroute"
            self._step_toward(z.cx, z.cy)
        else:
            self.state = "working"
            self.progress = min(100.0, self.progress + WORK_RATE)
        self.battery = max(0.0, self.battery - DRAIN)
        cur_progress = self.progress
        if self.progress >= 100.0:
            self.queue.pop(0)
            self.progress = 0.0
        return task_id, cur_progress

    def run(self):
        self.stub.Register(pb.RegisterRequest(drone_id=self.id, caps=list(self.caps)))
        print(f"{self.id} online. caps={sorted(self.caps)}", flush=True)
        while True:
            if self.battery <= 0.0:
                print(f"{self.id} battery depleted - going dark", flush=True)
                return  # stop heartbeating -> orchestrator will detect loss
            cur_task, cur_progress = self._execute_local()
            reply = self.stub.Heartbeat(pb.HeartbeatRequest(
                drone_id=self.id, state=self.state, battery=self.battery,
                pos=pb.Pos(x=self.x, y=self.y),
                current_task=cur_task, current_progress=cur_progress,
            ))
            new_queue = [(a.task_id, a.type, a.zone) for a in reply.queue]
            if [q[0] for q in new_queue] != [q[0] for q in self.queue]:
                self.queue = new_queue
                self.progress = 0.0 if not new_queue else self.progress
            if reply.standby:
                self.state = "standby"
            time.sleep(HEARTBEAT_INTERVAL)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CAPS:
        print(f"usage: python -m agent.drone_agent <{'|'.join(CAPS)}>")
        sys.exit(2)
    try:
        Agent(sys.argv[1]).run()
    except KeyboardInterrupt:
        print(f"\n{sys.argv[1]} terminated by operator", flush=True)
