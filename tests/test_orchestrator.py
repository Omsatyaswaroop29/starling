"""Orchestrator servicer, called directly (no network). Needs the generated
gRPC stubs: run `make proto` first."""
import json

import pytest

pb = pytest.importorskip("mission_pb2", reason="run `make proto` to generate the gRPC stubs")

from orchestrator.server import OrchestratorServicer  # noqa: E402
from starling.domain import DRONE_DEFS, DroneState  # noqa: E402
from starling.planner import DEFAULT_SPEC  # noqa: E402

HOME = {d[0]: d[2] for d in DRONE_DEFS}


def _started():
    svc = OrchestratorServicer(health_watch=False)
    svc.StartMission(pb.MissionSpecMsg(json=json.dumps(DEFAULT_SPEC)), None)
    return svc


def _heartbeat(svc, unit, state="idle"):
    x, y = HOME[unit]
    return svc.Heartbeat(pb.HeartbeatRequest(
        drone_id=unit, state=state, battery=100.0, pos=pb.Pos(x=x, y=y),
        current_task="", current_progress=-1.0), None)


def _unit(svc, unit):
    return next(d for d in svc._fleet if d.id == unit)


@pytest.mark.xfail(strict=True, reason="a reserve unit's own 'idle' heartbeat overwrites STANDBY")
def test_reserve_unit_stays_in_reserve_after_its_own_heartbeat():
    svc = _started()
    assert _unit(svc, "DELTA").state == DroneState.STANDBY

    reply = _heartbeat(svc, "DELTA", state="idle")  # what an agent with an empty queue reports

    assert _unit(svc, "DELTA").state == DroneState.STANDBY, "telemetry must not cancel a reserve order"
    assert reply.standby

    svc.InjectFault(pb.FaultRequest(drone_id="BRAVO"), None)
    assert any("reserve->DELTA" in line for line in svc._feed), "recovery log shows the reserve was activated"
