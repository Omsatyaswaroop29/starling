"""Planner, recovery, escalation policy, world sim and the deterministic intent
parser. Pure Python, no transport."""
import inspect

import pytest

from starling import cbba, intent, planner, policy, world
from starling.domain import DRONE_DEFS, Capability, DroneState, TaskStatus, default_fleet
from starling.planner import DEFAULT_SPEC, plan, reallocate
from starling.policy import EscalationPolicy


def _fresh():
    fleet = default_fleet()
    tasks = plan(DEFAULT_SPEC, fleet)
    return fleet, tasks


def _thermal(tasks):
    return next(t for t in tasks if t.required_cap == Capability.THERMAL)


def test_plan_assigns_every_task_to_a_capable_active_unit():
    fleet, tasks = _fresh()
    by = {d.id: d for d in fleet}
    assert by["DELTA"].state == DroneState.STANDBY, "the spec holds DELTA in reserve"
    assert by["DELTA"].queue == [], "a reserve unit takes no work in the first auction"
    for t in tasks:
        assert t.status == TaskStatus.QUEUED, "nothing is escalated up front"
        assert t.required_cap in by[t.assigned_to].caps


def test_allocation_code_names_no_unit():
    # roles must come from capabilities; a unit id in this code would be a hard-coded rule
    unit_ids = [d[0] for d in DRONE_DEFS]
    for module in (planner, cbba, policy):
        source = inspect.getsource(module)
        found = [u for u in unit_ids if u in source.replace('"standby": ["DELTA"]', "")]
        assert not found, f"{module.__name__} mentions {found}"


def test_loss_draws_the_reserve_into_the_auction():
    fleet, tasks = _fresh()
    by = {d.id: d for d in fleet}
    holder = _thermal(tasks).assigned_to
    events = reallocate(fleet, tasks, holder)
    assert by[holder].state == DroneState.DOWN
    assert _thermal(tasks).assigned_to == "DELTA", "the only other thermal-capable unit is the reserve"
    assert by["DELTA"].state != DroneState.STANDBY, "reserve activated"
    assert any(e["type"] == "reallocate" and e["reserve"] for e in events), "reserve activation is logged"


def test_escalates_when_capability_exhausted():
    fleet, tasks = _fresh()
    reallocate(fleet, tasks, "BRAVO")
    events = reallocate(fleet, tasks, "DELTA")  # the last thermal-capable unit
    assert _thermal(tasks).status == TaskStatus.ESCALATED
    assert _thermal(tasks).assigned_to is None
    reasons = [e["reason"] for e in events if e["type"] == "escalate"]
    assert reasons == ["no thermal-capable unit available"]


def test_losing_a_generalist_recovers_without_escalation():
    fleet, tasks = _fresh()
    events = reallocate(fleet, tasks, "CHARLIE")
    assert any(e["type"] == "reallocate" for e in events)
    assert all(t.status != TaskStatus.ESCALATED for t in tasks), "survivors cover CHARLIE's work"
    queued = sorted(tid for d in fleet for tid in d.queue)
    assert queued == sorted(t.id for t in tasks), "every task is in exactly one queue"


def test_losing_the_same_unit_twice_is_a_no_op():
    fleet, tasks = _fresh()
    reallocate(fleet, tasks, "ALPHA")
    assert reallocate(fleet, tasks, "ALPHA") == []


def test_policy_can_keep_the_reserve_out_of_recovery():
    fleet, tasks = _fresh()
    events = reallocate(fleet, tasks, "BRAVO", EscalationPolicy(activate_reserve=False))
    by = {d.id: d for d in fleet}
    assert by["DELTA"].state == DroneState.STANDBY, "reserve stays in reserve"
    assert _thermal(tasks).status == TaskStatus.ESCALATED
    assert any(e["type"] == "escalate" and "thermal" in e["reason"] for e in events)


def test_policy_escalates_everything_below_minimum_fleet_size():
    fleet, tasks = _fresh()
    events = reallocate(fleet, tasks, "ALPHA", EscalationPolicy(min_active_units=4))
    assert all(t.status == TaskStatus.ESCALATED for t in tasks)
    assert all(d.queue == [] for d in fleet), "no unit keeps acting once the mission is handed over"
    assert all("minimum viable size" in e["reason"] for e in events if e["type"] == "escalate")


@pytest.mark.xfail(strict=True, reason="reallocate() zeroes progress on every unfinished task")
def test_recovery_leaves_survivors_in_progress_work_alone():
    fleet, tasks = _fresh()
    by = {d.id: d for d in fleet}
    underway = []
    for _ in range(400):  # run until a unit other than BRAVO is partway through a task
        world.tick(fleet, tasks)
        underway = [t for t in tasks if 0 < t.progress < 100 and t.assigned_to != "BRAVO"]
        if underway:
            break
    assert underway, "expected a surviving unit to be mid-task"
    before = {t.id: (t.assigned_to, t.progress) for t in underway}

    reallocate(fleet, tasks, "BRAVO")

    for t in underway:
        assert (t.assigned_to, t.progress) == before[t.id], "work already done must not be thrown away"
        assert by[t.assigned_to].queue[0] == t.id, "the unit keeps the task it is working on"


def test_world_runs_mission_to_completion():
    fleet, tasks = _fresh()
    for _ in range(1500):
        world.tick(fleet, tasks)
        if world.mission_phase(tasks) != "running":
            break
    assert world.mission_phase(tasks) == "complete"
    assert all(t.status == TaskStatus.DONE for t in tasks)


def test_intent_fallback_parses_default_mission():
    spec = intent.parse(
        "Sweep the four blocks, run thermal over the collapse, map the corridor, keep one on standby.",
        use_llm=False,
    )
    types = sorted(t["type"] for t in spec["tasks"])
    assert types == ["map", "sweep", "sweep", "sweep", "sweep", "thermal"]
    assert spec["standby"] == ["DELTA"]
