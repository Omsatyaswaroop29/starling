"""Orchestrator process. Single source of truth for mission state. Owns:
  - planning (intent spec -> CBBA auction)
  - a health-watch loop that marks a unit DOWN via phi-accrual suspicion
  - re-auction / escalation when a unit is lost
  - a state stream for the UI

Run from the repo root after `make proto`:
    python -m orchestrator.server
"""
from __future__ import annotations

import threading
import time
from collections import deque
from concurrent import futures

import grpc

import mission_pb2 as pb
import mission_pb2_grpc as rpc
from starling import world
from starling.domain import DroneState, TaskStatus, default_fleet
from starling.phi_accrual import PhiAccrualDetector
from starling.planner import plan, reallocate
from starling.policy import EscalationPolicy
from starling.spec import DEFAULT_SPEC, SpecError

WATCH_INTERVAL = 0.5
# the only states an agent may report about itself; STANDBY and DOWN belong to the orchestrator
TELEMETRY_STATES = {s.value for s in (DroneState.IDLE, DroneState.ENROUTE, DroneState.WORKING)}
PHI_THRESHOLD = 8.5          # suspicion level that triggers loss handling
PHI_MIN_STD_DEV = 0.2        # floor so near-zero jitter doesn't make phi hair-trigger
PHI_FIRST_INTERVAL = 0.4     # matches agent.drone_agent.HEARTBEAT_INTERVAL


class OrchestratorServicer(rpc.OrchestratorServicer):
    def __init__(self, health_watch: bool = True):
        self._lock = threading.RLock()
        self._policy = EscalationPolicy(min_active_units=1, activate_reserve=True)
        self._fleet = default_fleet()
        self._tasks = []
        self._detectors = {}      # drone_id -> PhiAccrualDetector
        self._escalations = []
        self._t0 = time.time()
        self._phase = "idle"
        self._feed = deque(maxlen=200)
        self._last_phase_logged = None
        if health_watch:
            threading.Thread(target=self._health_watch, daemon=True).start()

    # ---- helpers ----
    def _log(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(f"[orch {time.strftime('%H:%M:%S')}]", line, flush=True)
        self._feed.append(f"{time.strftime('%H:%M:%S')}  {line}")

    def _apply_events(self, events):
        for e in events:
            if e["type"] == "fault":
                self._log(f"LOST {e['drone']} ({e['reason']}) - recovering")
            elif e["type"] == "reallocate":
                tag = "reserve->" if e.get("reserve") else ""
                self._log(f"  reallocated {e['task']} -> {tag}{e['to']}")
            elif e["type"] == "escalate":
                msg = f"{e['task']}: {e['reason']}"
                self._escalations.append(msg)
                self._log(f"  ESCALATION {msg}")

    def _detector(self, drone_id):
        det = self._detectors.get(drone_id)
        if det is None:
            det = PhiAccrualDetector(threshold=PHI_THRESHOLD, min_std_deviation=PHI_MIN_STD_DEV,
                                      first_interval_estimate=PHI_FIRST_INTERVAL)
            self._detectors[drone_id] = det
        return det

    # ---- RPCs ----
    def Register(self, request, context):
        with self._lock:
            self._detector(request.drone_id).heartbeat(time.monotonic())
            self._log(f"registered {request.drone_id} caps={list(request.caps)}")
        return pb.RegisterReply(ok=True)

    def Heartbeat(self, request, context):
        with self._lock:
            self._detector(request.drone_id).heartbeat(time.monotonic())
            d = next((x for x in self._fleet if x.id == request.drone_id), None)
            if d and d.state != DroneState.DOWN:
                # trust reported telemetry for live position/battery/state
                d.battery = request.battery
                d.x, d.y = request.pos.x, request.pos.y
                # A unit reports what it is doing; it does not get to cancel an order.
                # STANDBY is set by the plan and lifted only by a recovery auction.
                if d.state != DroneState.STANDBY and request.state in TELEMETRY_STATES:
                    d.state = DroneState(request.state)
                if request.current_task and request.current_progress >= 0:
                    t = next((t for t in self._tasks if t.id == request.current_task), None)
                    if t and t.status != TaskStatus.DONE:
                        t.progress = request.current_progress
                        t.status = TaskStatus.ACTIVE
                        if request.current_progress >= 100.0:
                            t.status = TaskStatus.DONE
                            self._log(f"DONE {t.id} ({t.type}@{t.zone}) by {d.id}")
                            if d.queue and d.queue[0] == t.id:
                                d.queue.pop(0)
                queue = [pb.Assignment(task_id=tid,
                                       type=self._task_type(tid),
                                       zone=self._task_zone(tid)) for tid in d.queue]
                return pb.HeartbeatReply(queue=queue, standby=(d.state == DroneState.STANDBY))
        return pb.HeartbeatReply(queue=[], standby=False)

    def _task_type(self, tid):
        t = next((t for t in self._tasks if t.id == tid), None)
        return t.type if t else ""

    def _task_zone(self, tid):
        t = next((t for t in self._tasks if t.id == tid), None)
        return t.zone if t else ""

    def StartMission(self, request, context):
        with self._lock:
            fleet = default_fleet()
            try:
                tasks = plan(request.json or DEFAULT_SPEC, fleet)
            except SpecError as e:
                # an invalid spec changes nothing: the current mission, if any, keeps running
                self._log(f"mission spec REJECTED: {e}")
                return pb.StartReply(ok=False, tasks=0, error=str(e))
            self._fleet, self._tasks = fleet, tasks
            self._escalations = []
            self._feed.clear()
            self._last_phase_logged = None
            self._t0 = time.time()
            self._phase = "running"
            self._log(f"mission start: {len(self._tasks)} tasks, "
                      f"reserve={[d.id for d in self._fleet if d.state == DroneState.STANDBY]}")
            return pb.StartReply(ok=True, tasks=len(self._tasks))

    def InjectFault(self, request, context):
        with self._lock:
            events = reallocate(self._fleet, self._tasks, request.drone_id,
                                 self._policy, reason="operator-injected fault")
            self._apply_events(events)
            self._detectors.pop(request.drone_id, None)
        return pb.FaultReply(ok=bool(events))

    def StreamState(self, request, context):
        while context.is_active():
            with self._lock:
                yield self._snapshot()
            time.sleep(0.25)

    # ---- internals ----
    def _snapshot(self):
        self._phase = world.mission_phase(self._tasks) if self._tasks else "idle"
        if self._phase != self._last_phase_logged and self._phase in ("complete", "escalated"):
            self._log(f"MISSION {self._phase.upper()}")
        self._last_phase_logged = self._phase
        return pb.MissionState(
            phase=self._phase,
            drones=[pb.DroneSnapshot(id=d.id, state=d.state.value, battery=d.battery,
                                     pos=pb.Pos(x=d.x, y=d.y),
                                     current_task=(d.queue[0] if d.queue else ""))
                    for d in self._fleet],
            tasks=[pb.TaskSnapshot(id=t.id, type=t.type, zone=t.zone, status=t.status.value,
                                   assigned_to=t.assigned_to or "", progress=t.progress)
                   for t in self._tasks],
            escalations=list(self._escalations),
            elapsed=time.time() - self._t0,
            log=list(self._feed),
        )

    def _health_watch(self):
        while True:
            time.sleep(WATCH_INTERVAL)
            with self._lock:
                if self._phase != "running":
                    continue
                now = time.monotonic()
                for d in list(self._fleet):
                    if d.state in (DroneState.DOWN, DroneState.STANDBY):
                        continue
                    det = self._detectors.get(d.id)
                    if det is None or det.is_suspect(now):
                        phi = det.phi(now) if det else float("inf")
                        events = reallocate(self._fleet, self._tasks, d.id,
                                             self._policy, reason=f"phi-accrual suspicion (phi={phi:.1f})")
                        self._apply_events(events)
                        self._detectors.pop(d.id, None)


def serve(port: int = 50051):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
    rpc.add_OrchestratorServicer_to_server(OrchestratorServicer(), server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    print(f"STARLING orchestrator listening on :{port}", flush=True)
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
