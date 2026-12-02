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


# ----------------------------- failure detection -----------------------------
class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _watched():
    """A servicer driven by a fake clock, with every unit registered and a mission running."""
    clock = FakeClock()
    svc = OrchestratorServicer(health_watch=False, clock=clock, echo=False)
    for unit in HOME:
        svc.Register(pb.RegisterRequest(drone_id=unit), None)
    svc.StartMission(pb.MissionSpecMsg(json=DEFAULT_SPEC.model_dump_json()), None)
    return svc, clock


def _beat_all(svc, clock, units, beats=20, interval=0.4):
    for _ in range(beats):
        clock.now += interval
        for unit in units:
            _heartbeat(svc, unit)


def _thermal(svc):
    return next(t for t in svc._tasks if t.type == "thermal")


def test_silent_unit_is_declared_lost_and_its_work_re_auctioned():
    svc, clock = _watched()
    _beat_all(svc, clock, HOME)
    svc.check_health()
    assert all(d.state != DroneState.DOWN for d in svc._fleet), "nobody is suspect while heartbeats arrive"

    _beat_all(svc, clock, [u for u in HOME if u != "BRAVO"], beats=10)  # BRAVO goes quiet for 4 s
    svc.check_health()
    assert _unit(svc, "BRAVO").state == DroneState.DOWN
    assert _thermal(svc).assigned_to == "DELTA"
    assert any("LOST BRAVO (phi-accrual suspicion" in line for line in svc._feed)
    assert any("reserve->DELTA" in line for line in svc._feed)


@pytest.mark.xfail(strict=True, reason="a short stall of the whole host is read as every unit dying")
def test_a_short_stall_of_every_unit_is_not_a_mass_loss():
    # Seen live: a busy laptop delayed every agent's heartbeats by under two seconds at once,
    # and three healthy units were written off together. A pause that short is the host, not the fleet.
    svc, clock = _watched()
    _beat_all(svc, clock, HOME)
    clock.now += 1.6
    svc.check_health()
    assert [d.id for d in svc._fleet if d.state == DroneState.DOWN] == []
    _beat_all(svc, clock, HOME, beats=5)
    svc.check_health()
    assert all(d.state != DroneState.DOWN for d in svc._fleet), "the fleet carries on once the stall ends"


def test_a_dead_reserve_is_noticed_before_it_is_needed():
    # the reserve holds no work, so nothing is re-planned when it dies; but it must be
    # marked DOWN, or the next recovery auction would hand thermal work to a dead unit
    svc, clock = _watched()
    _beat_all(svc, clock, HOME)
    queues = {d.id: list(d.queue) for d in svc._fleet}
    _beat_all(svc, clock, [u for u in HOME if u != "DELTA"], beats=10)
    svc.check_health()
    assert _unit(svc, "DELTA").state == DroneState.DOWN
    assert {d.id: list(d.queue) for d in svc._fleet if d.id != "DELTA"} == \
        {k: v for k, v in queues.items() if k != "DELTA"}, "losing an idle reserve moves nobody's work"

    svc.InjectFault(pb.FaultRequest(drone_id="BRAVO"), None)
    assert _thermal(svc).status.value == "escalated" and _thermal(svc).assigned_to is None
    assert any("no thermal-capable unit available" in e for e in svc._escalations)


def test_unit_that_never_registered_is_written_off_with_that_reason():
    clock = FakeClock()
    svc = OrchestratorServicer(health_watch=False, clock=clock, echo=False)
    for unit in ("ALPHA", "BRAVO", "DELTA"):
        svc.Register(pb.RegisterRequest(drone_id=unit), None)
    svc.StartMission(pb.MissionSpecMsg(json=""), None)
    svc.check_health()
    assert _unit(svc, "CHARLIE").state == DroneState.DOWN
    assert any("LOST CHARLIE (never registered)" in line for line in svc._feed)


def test_health_check_does_nothing_when_no_mission_is_running():
    clock = FakeClock()
    svc = OrchestratorServicer(health_watch=False, clock=clock, echo=False)
    clock.now += 3600
    svc.check_health()
    assert all(d.state != DroneState.DOWN for d in svc._fleet)


# --------------------------- what a heartbeat may change ---------------------------
def _report(svc, unit, task, progress, epoch):
    x, y = HOME[unit]
    return svc.Heartbeat(pb.HeartbeatRequest(drone_id=unit, state="working", battery=90.0, pos=pb.Pos(x=x, y=y),
                                             current_task=task, current_progress=progress,
                                             mission_epoch=epoch), None)


def test_progress_is_accepted_only_from_the_unit_that_owns_the_task():
    svc = _started()
    task = svc._tasks[0]
    owner = task.assigned_to
    other = next(u for u in HOME if u not in (owner, "DELTA"))
    _report(svc, other, task.id, 60.0, svc._epoch)
    assert task.progress == 0.0, "a unit cannot report progress on someone else's task"
    _report(svc, owner, task.id, 60.0, svc._epoch)
    assert task.progress == 60.0


def test_progress_from_a_previous_mission_is_ignored():
    # task ids restart at T1 on every mission, so a late report must not land on the new T1
    svc = _started()
    old_epoch = svc._epoch
    owner = svc._tasks[0].assigned_to
    svc.StartMission(pb.MissionSpecMsg(json=DEFAULT_SPEC.model_dump_json()), None)
    assert svc._epoch == old_epoch + 1
    task = svc._tasks[0]
    reply = _report(svc, task.assigned_to or owner, task.id, 100.0, old_epoch)
    assert task.progress == 0.0 and task.status.value != "done"
    assert reply.mission_epoch == svc._epoch, "the reply tells the unit which mission is current"


def test_completion_report_marks_the_task_done_and_advances_the_queue():
    svc = _started()
    unit = _unit(svc, "ALPHA")
    head = unit.queue[0]
    reply = _report(svc, "ALPHA", head, 100.0, svc._epoch)
    assert next(t for t in svc._tasks if t.id == head).status.value == "done"
    assert head not in unit.queue and head not in [a.task_id for a in reply.queue]


def test_a_unit_already_written_off_gets_no_work_back():
    svc = _started()
    svc.InjectFault(pb.FaultRequest(drone_id="ALPHA"), None)
    reply = _heartbeat(svc, "ALPHA", state="working")
    assert list(reply.queue) == [] and _unit(svc, "ALPHA").state == DroneState.DOWN


def test_task_with_no_capable_active_unit_is_escalated_when_the_mission_starts():
    svc = OrchestratorServicer(health_watch=False, echo=False)
    spec = '{"tasks": [{"type": "thermal", "zone": "COLLAPSE"}, {"type": "sweep", "zone": "BLK-1"}], ' \
           '"standby": ["BRAVO", "DELTA"]}'
    reply = svc.StartMission(pb.MissionSpecMsg(json=spec), None)
    assert reply.ok
    assert svc._escalations == ["T1: no thermal-capable unit available"]
