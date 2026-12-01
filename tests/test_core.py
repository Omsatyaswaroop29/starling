"""Tests for the core orchestration logic - planner, reallocation, policy,
world, intent. Pure Python, no transport. Run: python -m tests.test_core"""
from starling.domain import (
    default_fleet, Drone, DroneState, TaskStatus, Capability, Task,
)
from starling.planner import allocate, DEFAULT_SPEC
from starling.reallocator import handle_loss
from starling.policy import EscalationPolicy
from starling import world, intent


def _fresh():
    fleet = default_fleet()
    tasks = allocate(DEFAULT_SPEC, fleet)
    return fleet, tasks


def test_allocate_full_mission():
    fleet, tasks = _fresh()
    by = {d.id: d for d in fleet}
    assert by["DELTA"].state == DroneState.STANDBY, "DELTA should be held in reserve"
    thermal = [t for t in tasks if t.required_cap == Capability.THERMAL][0]
    assert thermal.assigned_to == "BRAVO", "thermal should go to BRAVO"
    mp = [t for t in tasks if t.required_cap == Capability.MAP][0]
    assert mp.assigned_to == "CHARLIE", "map should go to CHARLIE"
    sweeps = [t for t in tasks if t.required_cap == Capability.SWEEP]
    assert all(t.assigned_to in ("ALPHA", "CHARLIE") for t in sweeps), "sweeps to free sweepers"
    assert all(t.status != TaskStatus.ESCALATED for t in tasks), "nothing escalated up front"


def test_reallocate_promotes_reserve():
    fleet, tasks = _fresh()
    events = handle_loss(fleet, tasks, "BRAVO")
    by = {d.id: d for d in fleet}
    thermal = [t for t in tasks if t.required_cap == Capability.THERMAL][0]
    assert by["BRAVO"].state == DroneState.DOWN
    assert thermal.assigned_to == "DELTA", "only DELTA can cover thermal"
    assert by["DELTA"].state != DroneState.STANDBY, "reserve activated"
    assert any(e["type"] == "reallocate" and e["reserve"] for e in events), "reserve activation logged"


def test_escalates_when_capability_exhausted():
    fleet, tasks = _fresh()
    handle_loss(fleet, tasks, "BRAVO")          # thermal -> DELTA
    events = handle_loss(fleet, tasks, "DELTA")  # last thermal unit gone
    thermal = [t for t in tasks if t.required_cap == Capability.THERMAL][0]
    assert thermal.status == TaskStatus.ESCALATED
    assert any(e["type"] == "escalate" for e in events)


def test_recover_sweeps_without_escalation():
    fleet, tasks = _fresh()
    events = handle_loss(fleet, tasks, "CHARLIE")
    by = {d.id: d for d in fleet}
    assert by["CHARLIE"].state == DroneState.DOWN
    assert any(e["type"] == "reallocate" for e in events)
    assert all(t.status != TaskStatus.ESCALATED for t in tasks), "ALPHA/DELTA cover CHARLIE's work"


def test_policy_prefers_reserve_then_least_loaded():
    a = Drone("A", frozenset({Capability.SWEEP})); a.queue = ["t0"]
    b = Drone("B", frozenset({Capability.SWEEP}), state=DroneState.STANDBY)
    c = Drone("C", frozenset({Capability.SWEEP}))
    task = Task("T", "sweep", "BLK-1", Capability.SWEEP)
    d1 = EscalationPolicy().decide(task, [a, b, c])
    assert d1.action == "reallocate" and d1.drone_id == "B", "reserve chosen first"
    # no reserve in pool -> least loaded wins (C has empty queue, A has one)
    d2 = EscalationPolicy().decide(task, [a, c])
    assert d2.drone_id == "C", "least-loaded chosen"


def test_policy_escalates_with_no_capable_unit():
    a = Drone("A", frozenset({Capability.SWEEP}))
    task = Task("T", "thermal", "COLLAPSE", Capability.THERMAL)
    d = EscalationPolicy().decide(task, [a])
    assert d.action == "escalate" and "thermal" in d.reason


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


if __name__ == "__main__":
    import sys
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {e}")
        except Exception as e:  # noqa
            failed += 1
            print(f"  ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
