"""Simulated unit, one process each. It registers, then on every heartbeat
advances its own simulation one step, reports telemetry, and adopts whatever
queue the orchestrator hands back. Kill the process (Ctrl-C or SIGKILL) or let
its battery run out to simulate a real loss: the orchestrator's failure
detector notices the silence and recovers.

Run one per unit, from the repo root after `make proto`:
    python -m agent.drone_agent ALPHA
    python -m agent.drone_agent BRAVO
    ...

This is a simulation: there is no airframe, sensor or flight stack behind it.
"""
from __future__ import annotations

import argparse
import math
import sys
import threading

import grpc

import mission_pb2 as pb
import mission_pb2_grpc as rpc
from starling.domain import DRONE_DEFS, ZONES
from starling.world import DRAIN, NEAR, SPEED, WORK_RATE

HEARTBEAT_INTERVAL = 0.4

CAPS = {d[0]: {c.value for c in d[1]} for d in DRONE_DEFS}
HOME = {d[0]: d[2] for d in DRONE_DEFS}


class Agent:
    def __init__(self, drone_id: str, addr: str = "127.0.0.1:50051", *,
                 interval: float = HEARTBEAT_INTERVAL, steps_per_beat: int = 1, echo: bool = True):
        self.id = drone_id
        self.caps = CAPS[drone_id]
        self.x, self.y = HOME[drone_id]
        self.battery = 100.0
        self.queue = []          # [(task_id, type, zone)]
        self.progress = 0.0
        self.state = "idle"
        self.epoch = 0           # the mission this unit's queue and progress belong to
        self.interval = interval
        self.steps_per_beat = steps_per_beat   # > 1 runs the simulation faster than real time
        self.echo = echo
        self._stop = threading.Event()
        self.channel = grpc.insecure_channel(addr)
        self.stub = rpc.OrchestratorStub(self.channel)

    def stop(self) -> None:
        """Go silent, as a crashed unit would. No goodbye is sent."""
        self._stop.set()

    def _say(self, msg: str) -> None:
        if self.echo:
            print(msg, flush=True)

    def _step_toward(self, tx, ty):
        dx, dy = tx - self.x, ty - self.y
        dist = math.hypot(dx, dy)
        if dist < SPEED:
            self.x, self.y = tx, ty
        else:
            self.x += dx / dist * SPEED
            self.y += dy / dist * SPEED

    def _execute_local(self):
        """Advance the head task one step; return (task_id, progress) to report."""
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
        reported = self.progress
        if self.progress >= 100.0:
            self.queue.pop(0)
            self.progress = 0.0
        return task_id, reported

    def _adopt(self, reply) -> None:
        new_queue = [(a.task_id, a.type, a.zone) for a in reply.queue]
        if reply.mission_epoch != self.epoch:
            # a new mission: task ids restart at T1, so nothing carries over
            self.epoch, self.queue, self.progress = reply.mission_epoch, new_queue, 0.0
        elif [q[0] for q in new_queue] != [q[0] for q in self.queue]:
            head_changed = not new_queue or not self.queue or new_queue[0][0] != self.queue[0][0]
            self.queue = new_queue
            if head_changed:
                self.progress = 0.0  # progress belongs to the task it was earned on
        if reply.standby:
            self.state = "standby"

    def run(self):
        self.stub.Register(pb.RegisterRequest(drone_id=self.id, caps=sorted(self.caps)))
        self._say(f"{self.id} online. caps={sorted(self.caps)}")
        while not self._stop.is_set():
            if self.battery <= 0.0:
                self._say(f"{self.id} battery depleted - going dark")
                return  # stop heartbeating -> orchestrator will detect the loss
            cur_task, cur_progress = "", -1.0
            for _ in range(self.steps_per_beat):
                cur_task, cur_progress = self._execute_local()
                if cur_progress >= 100.0:
                    break  # report the completion before starting the next task
            reply = self.stub.Heartbeat(pb.HeartbeatRequest(
                drone_id=self.id, state=self.state, battery=self.battery,
                pos=pb.Pos(x=self.x, y=self.y),
                current_task=cur_task, current_progress=cur_progress, mission_epoch=self.epoch,
            ))
            self._adopt(reply)
            self._stop.wait(self.interval)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run one simulated STARLING unit.")
    ap.add_argument("unit", choices=sorted(CAPS))
    ap.add_argument("--addr", default="127.0.0.1:50051", help="orchestrator address")
    args = ap.parse_args(argv)
    try:
        Agent(args.unit, args.addr).run()
    except KeyboardInterrupt:
        print(f"\n{args.unit} terminated by operator", flush=True)
    except grpc.RpcError as e:
        sys.exit(f"{args.unit}: lost contact with the orchestrator at {args.addr} ({e.code().name})")


if __name__ == "__main__":
    main()
