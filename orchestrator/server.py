"""Orchestrator process. Single source of truth for mission state. Owns:
  - planning (validated spec -> CBBA auction)
  - a health-watch loop that marks a unit DOWN via phi-accrual suspicion
  - re-auction / escalation when a unit is lost
  - a state stream for the CLI and the dashboard

Run from the repo root after `make proto`:
    python -m orchestrator.server

Local-only by default: it binds to 127.0.0.1 and has no authentication or
transport security. Do not expose it to a network you do not control.
"""
from __future__ import annotations

import argparse
import threading
import time
from collections import deque
from collections.abc import Callable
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

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 50051
WATCH_INTERVAL = 0.5
# the only states an agent may report about itself; STANDBY and DOWN belong to the orchestrator
TELEMETRY_STATES = {s.value for s in (DroneState.IDLE, DroneState.ENROUTE, DroneState.WORKING)}
PHI_THRESHOLD = 8.5          # suspicion level that triggers loss handling
PHI_MIN_STD_DEV = 0.2        # floor so near-zero jitter doesn't make phi hair-trigger
HEARTBEAT_INTERVAL = 0.4     # what agents are expected to send; seeds each detector
ACCEPTABLE_PAUSE = 2.0       # silence forgiven before suspicion accrues: a busy host or a GC pause, not a crash


class OrchestratorServicer(rpc.OrchestratorServicer):
    def __init__(self, health_watch: bool = True, *, watch_interval: float = WATCH_INTERVAL,
                 heartbeat_interval: float = HEARTBEAT_INTERVAL, phi_threshold: float = PHI_THRESHOLD,
                 phi_min_std: float = PHI_MIN_STD_DEV, acceptable_pause: float = ACCEPTABLE_PAUSE,
                 clock: Callable[[], float] = time.monotonic,
                 policy: EscalationPolicy | None = None, echo: bool = True):
        self._lock = threading.RLock()
        self._policy = policy or EscalationPolicy(min_active_units=1, activate_reserve=True)
        self._clock = clock
        self._watch_interval = watch_interval
        self._detector_args = {"threshold": phi_threshold, "min_std_deviation": phi_min_std,
                               "acceptable_pause": acceptable_pause,
                               "first_interval_estimate": heartbeat_interval}
        self._echo = echo
        self._fleet = default_fleet()
        self._tasks = []
        self._epoch = 0           # bumps on every accepted StartMission
        self._detectors = {}      # drone_id -> PhiAccrualDetector
        self._escalations = []
        self._t0 = time.time()
        self._phase = "idle"
        self._feed = deque(maxlen=200)
        self._last_phase_logged = None
        self._stop = threading.Event()
        if health_watch:
            threading.Thread(target=self._health_watch, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    # ---- helpers ----
    def _log(self, *parts):
        line = " ".join(str(p) for p in parts)
        if self._echo:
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
            det = self._detectors[drone_id] = PhiAccrualDetector(**self._detector_args)
        return det

    def _task(self, tid):
        return next((t for t in self._tasks if t.id == tid), None)

    # ---- RPCs ----
    def Register(self, request, context):
        with self._lock:
            self._detector(request.drone_id).heartbeat(self._clock())
            self._log(f"registered {request.drone_id} caps={sorted(request.caps)}")
        return pb.RegisterReply(ok=True)

    def Heartbeat(self, request, context):
        with self._lock:
            self._detector(request.drone_id).heartbeat(self._clock())
            d = next((x for x in self._fleet if x.id == request.drone_id), None)
            if d is None or d.state == DroneState.DOWN:
                # unknown, or already written off: it gets no work back
                return pb.HeartbeatReply(queue=[], standby=False, mission_epoch=self._epoch)

            # trust reported telemetry for live position and battery
            d.battery = request.battery
            d.x, d.y = request.pos.x, request.pos.y
            # A unit reports what it is doing; it does not get to cancel an order.
            # STANDBY is set by the plan and lifted only by a recovery auction.
            if d.state != DroneState.STANDBY and request.state in TELEMETRY_STATES:
                d.state = DroneState(request.state)

            # Progress counts only if it is about this mission and a task this unit
            # still owns. Task ids restart at T1 on every mission, and a re-auction
            # can move a task while a heartbeat is in flight.
            t = self._task(request.current_task) if request.current_task else None
            current = request.mission_epoch == self._epoch
            open_task = t is not None and t.status not in (TaskStatus.DONE, TaskStatus.ESCALATED)
            if open_task and current and t.assigned_to == d.id and request.current_progress >= 0:
                t.progress = request.current_progress
                t.status = TaskStatus.ACTIVE
                if request.current_progress >= 100.0:
                    t.status = TaskStatus.DONE
                    self._log(f"DONE {t.id} ({t.type}@{t.zone}) by {d.id}")
                    if d.queue and d.queue[0] == t.id:
                        d.queue.pop(0)

            queue = [pb.Assignment(task_id=q.id, type=q.type, zone=q.zone)
                     for q in (self._task(tid) for tid in d.queue) if q]
            return pb.HeartbeatReply(queue=queue, standby=(d.state == DroneState.STANDBY),
                                     mission_epoch=self._epoch)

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
            self._epoch += 1
            self._escalations = []
            self._feed.clear()
            self._last_phase_logged = None
            self._t0 = time.time()
            self._phase = "running"
            self._log(f"mission start: {len(self._tasks)} tasks, "
                      f"reserve={[d.id for d in self._fleet if d.state == DroneState.STANDBY]}")
            for t in tasks:
                if t.status == TaskStatus.ESCALATED:
                    self._apply_events([{"type": "escalate", "task": t.id,
                                         "reason": self._policy.capability_reason(t)}])
            return pb.StartReply(ok=True, tasks=len(self._tasks))

    def InjectFault(self, request, context):
        with self._lock:
            events = reallocate(self._fleet, self._tasks, request.drone_id,
                                self._policy, reason="operator-injected fault")
            self._apply_events(events)
            self._detectors.pop(request.drone_id, None)
        return pb.FaultReply(ok=bool(events))

    def StreamState(self, request, context):
        while context.is_active() and not self._stop.is_set():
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

    def check_health(self) -> None:
        """One pass of the failure detector over every unit that is not already DOWN.

        Reserve units are watched too: a reserve that has died silently must not
        be handed work by the next recovery auction."""
        with self._lock:
            if not self._tasks or world.mission_phase(self._tasks) != "running":
                return
            now = self._clock()
            for d in list(self._fleet):
                if d.state == DroneState.DOWN:
                    continue
                det = self._detectors.get(d.id)
                if det is None:
                    reason = "never registered"
                elif det.is_suspect(now):
                    reason = f"phi-accrual suspicion (phi={det.phi(now):.1f})"
                else:
                    continue
                self._apply_events(reallocate(self._fleet, self._tasks, d.id, self._policy, reason=reason))
                self._detectors.pop(d.id, None)

    def _health_watch(self):
        while not self._stop.wait(self._watch_interval):
            self.check_health()


def build_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, **servicer_kwargs):
    """Create and start a server. Returns (server, servicer, bound_port); port 0 picks a free one."""
    servicer = OrchestratorServicer(**servicer_kwargs)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
    rpc.add_OrchestratorServicer_to_server(servicer, server)
    bound = server.add_insecure_port(f"{host}:{port}")
    server.start()
    return server, servicer, bound


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="STARLING orchestrator (gRPC).")
    ap.add_argument("--host", default=DEFAULT_HOST,
                    help="interface to bind (default 127.0.0.1; there is no auth or TLS, keep it local)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = ap.parse_args(argv)
    server, _, port = build_server(args.host, args.port)
    print(f"STARLING orchestrator listening on {args.host}:{port} (unauthenticated, local use only)", flush=True)
    server.wait_for_termination()


if __name__ == "__main__":
    main()
