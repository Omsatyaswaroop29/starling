"""Benchmarks. Pure Python, fixed seeds, so every number is reproducible.

  1. Allocation quality   CBBA vs a nearest-free greedy baseline
  2. Optimality gap       CBBA vs brute-force optimal on small instances
  3. Recovery             share of missions fully recovered after k units are lost,
                          on the built-in scenario (exhaustive) and on random worlds

Run from the repo root:  python -m bench            (full run, a few seconds)
                         python -m bench --quick    (smoke run for CI)
                         python -m bench --json out.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from itertools import permutations

from starling import metrics, planner
from starling.cbba import REWARD, AuctionTask, Bidder
from starling.cbba import cbba as solve
from starling.domain import Capability, Drone, DroneState, TaskStatus, Zone, default_fleet
from starling.spec import DEFAULT_SPEC

CAPS_POOL = [Capability.SWEEP, Capability.MAP, Capability.THERMAL]
TYPE_OF = {Capability.SWEEP: "sweep", Capability.MAP: "map", Capability.THERMAL: "thermal"}


# ------------------------------ allocation quality ------------------------------
def _costs(agents, paths, tk):
    return {a.id: metrics.route_time((a.x, a.y), [(tk[j].cx, tk[j].cy) for j in paths[a.id]])
            for a in agents}


def greedy(agents, tasks):
    """Nearest-free greedy: highest-reward task first, to the capable agent whose
    route currently ends closest. A common baseline, not a strong one."""
    paths = {a.id: [] for a in agents}
    end = {a.id: (a.x, a.y) for a in agents}
    for t in sorted(tasks, key=lambda x: -x.reward):
        cand = [a for a in agents if t.cap in a.caps]
        if not cand:
            continue
        a = min(cand, key=lambda a: math.hypot(t.cx - end[a.id][0], t.cy - end[a.id][1]))
        paths[a.id].append(t.id)
        end[a.id] = (t.cx, t.cy)
    return paths


def rand_instance(n_agents, n_tasks, rng):
    agents = []
    for i in range(n_agents):
        caps = set(rng.sample(CAPS_POOL, k=rng.randint(1, 3)))
        agents.append(Bidder(f"A{i}", frozenset(caps), rng.uniform(0, 1000), rng.uniform(0, 600)))
    # guarantee feasibility: every capability present in the fleet
    union = set().union(*[a.caps for a in agents])
    for c in CAPS_POOL:
        if c not in union:
            agents[rng.randrange(n_agents)].caps = frozenset(set(agents[0].caps) | {c})
    tasks = []
    for j in range(n_tasks):
        c = rng.choice(CAPS_POOL)
        tasks.append(AuctionTask(f"T{j}", c, rng.uniform(0, 1000), rng.uniform(0, 600), REWARD[c]))
    return agents, tasks


def bench_quality(trials=500, n_agents=5, n_tasks=10, seed=7):
    rng = random.Random(seed)
    cb_span = cb_tot = gr_span = gr_tot = 0.0
    for _ in range(trials):
        agents, tasks = rand_instance(n_agents, n_tasks, rng)
        tk = {t.id: t for t in tasks}
        _, cpath = solve(agents, tasks)
        gpath = greedy(agents, tasks)
        cc, gc = _costs(agents, cpath, tk), _costs(agents, gpath, tk)
        cb_span += metrics.makespan(cc)
        cb_tot += metrics.total_travel(cc)
        gr_span += metrics.makespan(gc)
        gr_tot += metrics.total_travel(gc)
    return {
        "trials": trials, "agents": n_agents, "tasks": n_tasks,
        "cbba_makespan": cb_span / trials, "greedy_makespan": gr_span / trials,
        "cbba_travel": cb_tot / trials, "greedy_travel": gr_tot / trials,
        "makespan_change_pct": 100 * (cb_span - gr_span) / gr_span,
        "travel_change_pct": 100 * (cb_tot - gr_tot) / gr_tot,
    }


def bench_optimality(trials=200, n_agents=3, n_tasks=4, seed=11):
    rng = random.Random(seed)
    gap = 0.0
    for _ in range(trials):
        agents, tasks = rand_instance(n_agents, n_tasks, rng)
        tk = {t.id: t for t in tasks}
        _, cpath = solve(agents, tasks)
        cb = metrics.makespan(_costs(agents, cpath, tk))
        opt = metrics.brute_force_min_makespan(agents, tasks)
        gap += (cb / opt - 1.0) if opt > 0 else 0.0
    return {"trials": trials, "agents": n_agents, "tasks": n_tasks,
            "mean_optimality_gap_pct": 100 * gap / trials}


# ----------------------------------- recovery -----------------------------------
def _audit(fleet, tasks):
    """Check one post-recovery state. Returns (escalated?, wrong_escalations, bad_assignments).

    wrong_escalation: a task was handed to a human although a live unit could do it.
    bad_assignment:   a task is not escalated but is not queued on exactly one live,
                      capable unit."""
    alive = [d for d in fleet if d.state != DroneState.DOWN]
    queued: dict[str, list[Drone]] = {}
    for d in alive:
        for tid in d.queue:
            queued.setdefault(tid, []).append(d)
    wrong = bad = 0
    escalated = False
    for t in tasks:
        if t.status == TaskStatus.ESCALATED:
            escalated = True
            if any(t.required_cap in d.caps for d in alive):
                wrong += 1
        else:
            holders = queued.get(t.id, [])
            if len(holders) != 1 or t.required_cap not in holders[0].caps or holders[0].id != t.assigned_to:
                bad += 1
    return escalated, wrong, bad


def bench_recovery_builtin(max_losses=3):
    """The built-in scenario (4 units, 6 tasks, one reserve), every ordered way
    of losing k units. Exhaustive, so these are exact fractions, not estimates."""
    ids = [d.id for d in default_fleet()]
    rows = []
    for k in range(1, max_losses + 1):
        recovered = total = wrong = bad = 0
        for order in permutations(ids, k):
            fleet = default_fleet()
            tasks = planner.plan(DEFAULT_SPEC, fleet)
            for lost in order:
                planner.reallocate(fleet, tasks, lost)
            escalated, w, b = _audit(fleet, tasks)
            total += 1
            recovered += not escalated
            wrong += w
            bad += b
        rows.append({"losses": k, "cases": total, "recovered": recovered,
                     "recovered_pct": 100 * recovered / total,
                     "wrong_escalations": wrong, "bad_assignments": bad})
    return rows


def rand_world(n_units, n_tasks, rng):
    """A random world for the real planner: zones, a fleet with one reserve unit,
    and a spec. Every capability is present among the active (non-reserve) units,
    so the mission is feasible before anything is lost."""
    zones = {f"Z{j}": Zone(f"Z{j}", "area", rng.uniform(0, 1000), rng.uniform(0, 600), f"Zone {j}")
             for j in range(n_tasks)}
    fleet = [Drone(id=f"U{i}", caps=frozenset(rng.sample(CAPS_POOL, k=rng.randint(1, 3))),
                   x=rng.uniform(0, 1000), y=rng.uniform(0, 600)) for i in range(n_units)]
    reserve = rng.choice(fleet)
    active = [d for d in fleet if d is not reserve]
    for c in CAPS_POOL:
        if not any(c in d.caps for d in active):
            d = rng.choice(active)
            d.caps = d.caps | {c}
    spec = {"tasks": [{"type": TYPE_OF[rng.choice(CAPS_POOL)], "zone": z} for z in zones],
            "standby": [reserve.id]}
    return zones, fleet, spec


def bench_recovery_random(trials=2000, n_units=5, n_tasks=10, max_losses=3, seed=3):
    """Random worlds through the real plan -> lose k units -> re-auction path."""
    rows = []
    for k in range(1, max_losses + 1):
        rng = random.Random(seed + k)
        recovered = wrong = bad = 0
        for _ in range(trials):
            zones, fleet, spec = rand_world(n_units, n_tasks, rng)
            tasks = planner.plan(spec, fleet, zones)
            for lost in rng.sample([d.id for d in fleet], k):
                planner.reallocate(fleet, tasks, lost, zones=zones)
            escalated, w, b = _audit(fleet, tasks)
            recovered += not escalated
            wrong += w
            bad += b
        rows.append({"losses": k, "cases": trials, "recovered": recovered,
                     "recovered_pct": 100 * recovered / trials,
                     "wrong_escalations": wrong, "bad_assignments": bad})
    return rows


def run(quick: bool = False) -> dict:
    scale = 0.1 if quick else 1.0
    return {
        "quality": bench_quality(trials=int(500 * scale)),
        "optimality": bench_optimality(trials=int(200 * scale)),
        "recovery_builtin": bench_recovery_builtin(),
        "recovery_random": bench_recovery_random(trials=int(2000 * scale)),
    }


def report(r: dict) -> str:
    q, o = r["quality"], r["optimality"]
    out = [
        f"== allocation quality: CBBA vs greedy "
        f"({q['trials']} random instances, {q['agents']} agents / {q['tasks']} tasks) ==",
        f"  makespan      CBBA {q['cbba_makespan']:6.1f}s   greedy {q['greedy_makespan']:6.1f}s"
        f"   {q['makespan_change_pct']:+.1f}%",
        f"  total travel  CBBA {q['cbba_travel']:6.1f}s   greedy {q['greedy_travel']:6.1f}s"
        f"   {q['travel_change_pct']:+.1f}%",
        "",
        f"== optimality gap: CBBA vs brute force "
        f"({o['trials']} random instances, {o['agents']} agents / {o['tasks']} tasks) ==",
        f"  mean makespan above optimal: {o['mean_optimality_gap_pct']:.1f}%",
    ]
    for title, key in (
        ("recovery, built-in scenario (4 units, 6 tasks; every ordered loss, exact)", "recovery_builtin"),
        ("recovery, random worlds (5 units incl. 1 reserve, 10 tasks)", "recovery_random"),
    ):
        out += ["", f"== {title} ==",
                "  units lost   cases   fully recovered   escalated to human   wrong escalations"
                "   bad assignments"]
        for row in r[key]:
            out.append(
                f"  {row['losses']:^10}   {row['cases']:>5}   {row['recovered_pct']:>14.1f}%"
                f"   {100 - row['recovered_pct']:>17.1f}%   {row['wrong_escalations']:>17}"
                f"   {row['bad_assignments']:>15}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="10%% of the trials (CI smoke run)")
    ap.add_argument("--json", metavar="PATH", help="also write the raw results as JSON")
    args = ap.parse_args()
    results = run(quick=args.quick)
    print(report(results))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=2)
    broken = sum(row["wrong_escalations"] + row["bad_assignments"]
                 for key in ("recovery_builtin", "recovery_random") for row in results[key])
    if broken:
        raise SystemExit(f"recovery audit failed: {broken} wrong escalations or bad assignments")


if __name__ == "__main__":
    main()
