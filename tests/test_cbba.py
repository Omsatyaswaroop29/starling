"""Tests for the CBBA allocator and CBBA-based recovery. Pure Python."""
import random

import bench
from starling import cbba, planner
from starling.cbba import REWARD, AuctionTask, Bidder, bridge_graph, cbba_decentralized, ring_graph
from starling.domain import Capability, Drone, DroneState, TaskStatus, Zone, default_fleet
from starling.planner import auction_tasks, bidders, build_tasks
from starling.spec import DEFAULT_SPEC


def _fresh():
    fleet = default_fleet()
    tasks = planner.plan(DEFAULT_SPEC, fleet)
    return fleet, tasks


def test_conflict_free_every_task_assigned_once():
    fleet, tasks = _fresh()
    winners = [t.assigned_to for t in tasks]
    assert all(w is not None for w in winners), "every task has a winner"
    # each task appears in exactly one drone queue
    all_queued = [tid for d in fleet for tid in d.queue]
    assert sorted(all_queued) == sorted(t.id for t in tasks), "no duplicate/missing assignments"


def test_thermal_role_is_emergent_not_hardcoded():
    fleet, tasks = _fresh()
    by = {d.id: d for d in fleet}
    thermal = [t for t in tasks if t.required_cap == Capability.THERMAL][0]
    # whoever won thermal MUST be thermal-capable - the auction enforces it
    assert thermal.assigned_to is not None
    assert Capability.THERMAL in by[thermal.assigned_to].caps


def test_load_is_spread_across_units():
    fleet, tasks = _fresh()
    working = [d for d in fleet if d.state != DroneState.STANDBY and d.queue]
    assert len(working) >= 2, "auction should spread work, not dump it on one unit"


def test_recovery_reassigns_when_capable_survivor_exists():
    fleet, tasks = _fresh()
    by = {d.id: d for d in fleet}
    victim = next(d.id for d in fleet if Capability.THERMAL not in d.caps and d.queue)
    events = planner.reallocate(fleet, tasks, victim)
    assert by[victim].state == DroneState.DOWN
    assert all(t.status != TaskStatus.ESCALATED for t in tasks), "capable survivors absorb the work"
    assert any(e["type"] == "reallocate" for e in events)


def test_recovery_escalates_when_capability_exhausted():
    fleet, tasks = _fresh()
    thermal_units = [d.id for d in fleet if Capability.THERMAL in d.caps]
    last = None
    for uid in thermal_units:
        ev = planner.reallocate(fleet, tasks, uid)
        last = ev
    thermal = [t for t in tasks if t.required_cap == Capability.THERMAL][0]
    assert thermal.status == TaskStatus.ESCALATED
    assert any(e["type"] == "escalate" for e in last)


def test_cbba_terminates_and_is_stable():
    # running twice on identical input yields identical assignment
    f1, t1 = _fresh()
    f2, t2 = _fresh()
    a1 = {t.id: t.assigned_to for t in t1}
    a2 = {t.id: t.assigned_to for t in t2}
    assert a1 == a2, "deterministic, converged assignment"


def _decentralized_assignment(graph_fn, fleet=None, exclude_standby=True):
    fleet = fleet if fleet is not None else default_fleet()
    agents = bidders(fleet, include_standby=not exclude_standby)
    tasks = build_tasks(DEFAULT_SPEC)
    graph = graph_fn([a.id for a in agents])
    assignment, path = cbba_decentralized(agents, auction_tasks(tasks), graph)
    return agents, tasks, assignment, path


def test_decentralized_matches_centralized_on_a_complete_graph():
    agents = bidders(default_fleet())
    tasks = auction_tasks(build_tasks(DEFAULT_SPEC))
    complete = {a.id: [o.id for o in agents if o.id != a.id] for a in agents}
    central, _ = cbba.cbba(agents, tasks)
    decentral, _ = cbba_decentralized(agents, tasks, complete)
    assert central == decentral, "same auction, full graph - results must agree"


def test_decentralized_conflict_free_over_a_ring_no_central_node():
    agents, tasks, assignment, path = _decentralized_assignment(ring_graph)
    assert all(w is not None for w in assignment.values()), "every task has a winner over a ring"
    all_queued = [tid for p in path.values() for tid in p]
    assert sorted(all_queued) == sorted(assignment.keys()), "no duplicate/missing assignments"
    by_id = {a.id: a for a in agents}
    for t in tasks:
        winner = assignment[t.id]
        assert t.required_cap in by_id[winner].caps, "ring consensus still respects capability gating"


def test_decentralized_conflict_free_across_a_bridge_multi_hop():
    agents, tasks, assignment, path = _decentralized_assignment(bridge_graph)
    assert all(w is not None for w in assignment.values()), "info must cross the single bridge edge"
    all_queued = [tid for p in path.values() for tid in p]
    assert sorted(all_queued) == sorted(assignment.keys()), "no duplicates even with one bridge hop"


def test_decentralized_recovery_over_partial_graph_promotes_reserve():
    # DEFAULT_SPEC holds DELTA in reserve (standby); BRAVO, the only other
    # thermal unit, is then lost. Admitting DELTA (exclude_standby=False) is
    # exactly what reallocate() does on a real loss - the reserve gets pulled
    # into the re-auction, here over a ring instead of a central node.
    fleet = default_fleet()
    for d in fleet:
        d.state = DroneState.STANDBY if d.id in DEFAULT_SPEC.standby else DroneState.IDLE
    fleet = [d for d in fleet if d.id != "BRAVO"]
    agents, tasks, assignment, path = _decentralized_assignment(
        ring_graph, fleet=fleet, exclude_standby=False)
    thermal = [t for t in tasks if t.required_cap == Capability.THERMAL][0]
    assert assignment[thermal.id] == "DELTA", "only DELTA can cover thermal once BRAVO is gone"


# ---------------------------------------------------------------------------
# Convergence. Travel is shared between nearby tasks, so a task can be worth
# MORE to a unit once a neighbouring task is already in its bundle. Raw
# marginal bids therefore rise as a bundle grows, which breaks the diminishing-
# marginal-gain property CBBA needs: two units outbid and release each other
# forever. This is the smallest instance found that does it (2 units, 4 tasks).
# ---------------------------------------------------------------------------
def _oscillating_instance():
    sweep = Capability.SWEEP
    agents = [Bidder("A0", frozenset({sweep}), 140, 312), Bidder("A1", frozenset({sweep}), 84, 5)]
    tasks = [AuctionTask(f"T{j}", sweep, x, y, REWARD[sweep])
             for j, (x, y) in enumerate([(212, 227), (49, 216), (29, 255), (335, 326)])]
    return agents, tasks


def test_auction_settles_and_assigns_every_task_on_a_non_submodular_instance():
    agents, tasks = _oscillating_instance()
    settled, path = cbba.cbba(agents, tasks, max_iters=200)
    one_more, _ = cbba.cbba(agents, tasks, max_iters=201)
    assert settled == one_more, "the result must not depend on which iteration the loop stopped at"
    assert all(winner is not None for winner in settled.values()), "both units can do every task"
    assert sorted(t for p in path.values() for t in p) == sorted(settled), "each task in exactly one path"


def test_decentralized_auction_settles_on_the_same_instance():
    agents, tasks = _oscillating_instance()
    graph = ring_graph([a.id for a in agents])
    settled, path = cbba_decentralized(agents, tasks, graph, max_rounds=300)
    one_more, _ = cbba_decentralized(agents, tasks, graph, max_rounds=301)
    assert settled == one_more
    assert all(winner is not None for winner in settled.values())
    assert sorted(t for p in path.values() for t in p) == sorted(settled)


def test_recovery_never_escalates_a_task_a_live_unit_could_do():
    # property check over random worlds: plan, lose two units, audit the outcome
    rng = random.Random(5)
    wrong = bad = 0
    for _ in range(600):
        zones, fleet, spec = bench.rand_world(5, 10, rng)
        tasks = planner.plan(spec, fleet, zones)
        for lost in rng.sample([d.id for d in fleet], 2):
            planner.reallocate(fleet, tasks, lost, zones=zones)
        _, w, b = bench._audit(fleet, tasks)
        wrong += w
        bad += b
    assert (wrong, bad) == (0, 0), "escalation is only for work no surviving unit is capable of"


def test_a_task_whose_bid_has_decayed_to_nothing_is_still_placed():
    # 100 km away at 6 units/s: the time-discounted bid underflows to zero, so the
    # auction itself leaves the task unbid. Low value is not grounds for escalation.
    zones = {"NEAR": Zone("NEAR", "area", 10, 0, "near"), "FAR": Zone("FAR", "area", 100_000, 0, "far")}
    fleet = [Drone(id="U0", caps=frozenset({Capability.SWEEP}), x=0, y=0)]
    spec = {"tasks": [{"type": "sweep", "zone": "NEAR"}, {"type": "sweep", "zone": "FAR"}]}
    valid = planner.validate_spec(spec, planner.world_context(fleet, zones))
    raw, _ = cbba.cbba(planner.bidders(fleet), auction_tasks(build_tasks(valid), zones))
    assert raw["T2"] is None, "precondition: the auction alone does not bid on it"

    tasks = planner.plan(spec, fleet, zones)
    assert [t.assigned_to for t in tasks] == ["U0", "U0"]
    assert fleet[0].queue == ["T1", "T2"], "near task first, far task appended"
    assert all(t.status == TaskStatus.QUEUED for t in tasks)
