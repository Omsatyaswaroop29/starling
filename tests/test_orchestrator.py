"""Orchestrator servicer, called directly (no network). Needs the generated
gRPC stubs: run `make proto` first."""
import pytest

pb = pytest.importorskip("mission_pb2", reason="run `make proto` to generate the gRPC stubs")

from orchestrator.server import OrchestratorServicer  # noqa: E402
from starling.domain import DRONE_DEFS, DroneState  # noqa: E402
from starling.spec import DEFAULT_SPEC  # noqa: E402

HOME = {d[0]: d[2] for d in DRONE_DEFS}


def _started():
    svc = OrchestratorServicer(health_watch=False)
    svc.StartMission(pb.MissionSpecMsg(json=DEFAULT_SPEC.model_dump_json()), None)
    return svc


def _heartbeat(svc, unit, state="idle"):
    x, y = HOME[unit]
    return svc.Heartbeat(pb.HeartbeatRequest(
        drone_id=unit, state=state, battery=100.0, pos=pb.Pos(x=x, y=y),
        current_task="", current_progress=-1.0), None)


def _unit(svc, unit):
    return next(d for d in svc._fleet if d.id == unit)


def test_reserve_unit_stays_in_reserve_after_its_own_heartbeat():
    svc = _started()
    assert _unit(svc, "DELTA").state == DroneState.STANDBY

    reply = _heartbeat(svc, "DELTA", state="idle")  # what an agent with an empty queue reports

    assert _unit(svc, "DELTA").state == DroneState.STANDBY, "telemetry must not cancel a reserve order"
    assert reply.standby

    svc.InjectFault(pb.FaultRequest(drone_id="BRAVO"), None)
    assert any("reserve->DELTA" in line for line in svc._feed), "recovery log shows the reserve was activated"


def test_invalid_spec_is_rejected_with_the_reason():
    svc = OrchestratorServicer(health_watch=False)
    reply = svc.StartMission(pb.MissionSpecMsg(json='{"tasks": [{"type": "sweep", "zone": "BLK-9"}]}'), None)
    assert not reply.ok and reply.tasks == 0
    assert "unknown zone 'BLK-9'" in reply.error
    assert any("mission spec REJECTED" in line for line in svc._feed), "the rejection is on the record"


def test_invalid_spec_does_not_disturb_a_running_mission():
    svc = _started()
    before = [(t.id, t.assigned_to, t.status) for t in svc._tasks]
    reply = svc.StartMission(pb.MissionSpecMsg(json="{not json"), None)
    assert not reply.ok and "not valid JSON" in reply.error
    assert [(t.id, t.assigned_to, t.status) for t in svc._tasks] == before


def test_empty_spec_starts_the_default_mission():
    svc = OrchestratorServicer(health_watch=False)
    reply = svc.StartMission(pb.MissionSpecMsg(json=""), None)
    assert reply.ok and reply.tasks == len(DEFAULT_SPEC.tasks) and reply.error == ""
