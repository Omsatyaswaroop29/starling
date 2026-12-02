"""End to end over real gRPC: an orchestrator server, four agent clients on
threads, and the failure detector running on the wall clock. Time is compressed
(fast heartbeats, several simulation steps per beat) so a mission takes seconds.

Needs the generated stubs (`make proto`). Deselect with: pytest -m "not integration"
"""
import contextlib
import threading
import time

import pytest

pb = pytest.importorskip("mission_pb2", reason="run `make proto` to generate the gRPC stubs")
grpc = pytest.importorskip("grpc")

import mission_pb2_grpc as rpc  # noqa: E402
from agent.drone_agent import Agent  # noqa: E402
from orchestrator.server import build_server  # noqa: E402
from starling.spec import DEFAULT_SPEC  # noqa: E402

pytestmark = pytest.mark.integration

UNITS = ("ALPHA", "BRAVO", "CHARLIE", "DELTA")
BEAT = 0.02          # heartbeat interval, seconds
DEADLINE = 30.0      # generous: a healthy run takes about four seconds


class Rig:
    """A running orchestrator plus four agents, torn down on exit."""

    def __enter__(self):
        self.server, self.servicer, port = build_server(
            "127.0.0.1", 0, watch_interval=0.05, heartbeat_interval=BEAT,
            phi_min_std=0.15, acceptable_pause=0.0,  # about a second of silence before a unit is written off
            echo=False)
        addr = f"127.0.0.1:{port}"
        self.channel = grpc.insecure_channel(addr)
        self.stub = rpc.OrchestratorStub(self.channel)
        self.agents = {u: Agent(u, addr, interval=BEAT, steps_per_beat=2, echo=False) for u in UNITS}
        self.threads = [threading.Thread(target=self._fly, args=(a,), daemon=True) for a in self.agents.values()]
        for t in self.threads:
            t.start()
        self._wait(lambda: len(self.servicer._detectors) == len(UNITS), "all units to register")
        return self

    @staticmethod
    def _fly(agent):
        with contextlib.suppress(grpc.RpcError):  # the server going away at teardown is expected
            agent.run()

    def _wait(self, condition, what, timeout=5.0):
        end = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < end, f"timed out waiting for {what}"
            time.sleep(0.01)

    def crash(self, unit):
        self.agents[unit].stop()  # stops heartbeating without telling anyone

    def run_to_end(self):
        """Follow the state stream until the mission leaves 'running'; return the final state."""
        state = None
        for state in self.stub.StreamState(pb.StreamRequest(client="test"), timeout=DEADLINE):
            if state.phase in ("complete", "escalated"):
                break
        return state

    def __exit__(self, *exc):
        for agent in self.agents.values():
            agent.stop()
        self.servicer.stop()
        self.server.stop(0)
        for t in self.threads:
            t.join(timeout=2)
        self.channel.close()


def _start(rig, spec_json=None):
    return rig.stub.StartMission(pb.MissionSpecMsg(json=spec_json or DEFAULT_SPEC.model_dump_json()))


def test_mission_runs_to_completion_over_grpc():
    with Rig() as rig:
        assert _start(rig).ok
        state = rig.run_to_end()
        assert state.phase == "complete"
        assert all(t.status == "done" for t in state.tasks) and len(state.tasks) == 6
        assert not state.escalations
        assert next(d for d in state.drones if d.id == "DELTA").state == "standby", "reserve never needed"


def test_crashed_unit_is_detected_and_its_work_is_finished_by_the_reserve():
    with Rig() as rig:
        assert _start(rig).ok
        time.sleep(0.2)
        rig.crash("BRAVO")  # no fault is injected: only its heartbeats stop
        state = rig.run_to_end()
        log = "\n".join(state.log)
        assert "LOST BRAVO (phi-accrual suspicion" in log, log
        assert "reserve->DELTA" in log, log
        assert state.phase == "complete" and all(t.status == "done" for t in state.tasks)
        thermal = next(t for t in state.tasks if t.type == "thermal")
        assert thermal.assigned_to == "DELTA"
        assert next(d for d in state.drones if d.id == "BRAVO").state == "down"


def test_losing_both_thermal_units_escalates_thermal_and_finishes_the_rest():
    with Rig() as rig:
        assert _start(rig).ok
        time.sleep(0.2)
        rig.crash("DELTA")  # the idle reserve dies first, silently
        rig.crash("BRAVO")
        state = rig.run_to_end()
        assert state.phase == "escalated"
        by_type = {}
        for t in state.tasks:
            by_type.setdefault(t.type, []).append(t.status)
        assert by_type["thermal"] == ["escalated"], "never handed to the dead reserve"
        assert set(by_type["sweep"]) == {"done"} and by_type["map"] == ["done"]
        assert any("no thermal-capable unit available" in e for e in state.escalations)


def test_invalid_spec_is_refused_over_the_wire_and_nothing_starts():
    with Rig() as rig:
        reply = _start(rig, '{"tasks": [{"type": "sweep", "zone": "BLK-9"}]}')
        assert not reply.ok and "unknown zone 'BLK-9'" in reply.error
        state = next(iter(rig.stub.StreamState(pb.StreamRequest(client="test"), timeout=5)))
        assert state.phase == "idle" and len(state.tasks) == 0


def test_restarting_a_mission_mid_flight_does_not_carry_progress_over():
    with Rig() as rig:
        assert _start(rig).ok
        rig._wait(lambda: any(0 < t.progress < 100 for t in rig.servicer._tasks), "work to be under way")
        assert _start(rig).ok  # same spec again: task ids restart at T1
        with rig.servicer._lock:
            assert all(t.progress == 0 for t in rig.servicer._tasks), "the new mission starts from zero"
        state = rig.run_to_end()
        assert state.phase == "complete" and all(t.status == "done" for t in state.tasks)
