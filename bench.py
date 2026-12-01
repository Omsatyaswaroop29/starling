"""Benchmarks for the report. Pure Python, deterministic seed.

  1. Allocation quality: CBBA vs nearest-free greedy (makespan, total travel)
  2. Optimality gap: CBBA vs brute-force optimal on small instances
  3. Failure recovery: % of missions fully recovered under random unit loss

Run from the repo root:  python -m bench
"""
from __future__ import annotations

import math
import random

from starling import metrics, planner
from starling.cbba import REWARD, AuctionTask, Bidder
from starling.cbba import cbba as solve
from starling.domain import Capability, DroneState, TaskStatus, default_fleet
from starling.planner import DEFAULT_SPEC

CAPS_POOL = [Capability.SWEEP, Capability.MAP, Capability.THERMAL]


def _route_time(start, centers, speed=6.0):
    t, (x, y) = 0.0, start
    for (cx, cy) in centers:
        t += math.hypot(cx - x, cy - y) / speed
        x, y = cx, cy
    return t


def _costs(agents, paths, tk):
    return {a.id: _route_time((a.x, a.y), [(tk[j].cx, tk[j].cy) for j in paths[a.id]]) for a in agents}


def greedy(agents, tasks):
    """Nearest-free greedy: each task to the capable agent whose route-end is
    closest. A reasonable, common baseline."""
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
        "cbba_makespan": cb_span / trials, "greedy_makespan": gr_span / trials,
        "cbba_travel": cb_tot / trials, "greedy_travel": gr_tot / trials,
        "makespan_improve": 100 * (gr_span - cb_span) / gr_span,
        "travel_improve": 100 * (gr_tot - cb_tot) / gr_tot,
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
    return {"mean_optimality_gap_pct": 100 * gap / trials}


def bench_recovery(trials=1000, seed=3):
    rng = random.Random(seed)
    recovered = escalated = 0
    for _ in range(trials):
        fleet = default_fleet()
        tasks = planner.plan(DEFAULT_SPEC, fleet)
        live = [d for d in fleet if d.state != DroneState.STANDBY]
        victim = rng.choice(live).id
        planner.reallocate(fleet, tasks, victim)
        if any(t.status == TaskStatus.ESCALATED for t in tasks):
            escalated += 1
        else:
            recovered += 1
    return {"auto_recovered_pct": 100 * recovered / trials,
                "escalated_pct": 100 * escalated / trials}


if __name__ == "__main__":
    print("== allocation quality (500 trials, 5 agents / 10 tasks) ==")
    q = bench_quality()
    print(f"  makespan   CBBA {q['cbba_makespan']:.1f}s  vs greedy {q['greedy_makespan']:.1f}s"
          f"   -> {q['makespan_improve']:+.1f}%")
    print(f"  travel     CBBA {q['cbba_travel']:.1f}s  vs greedy {q['greedy_travel']:.1f}s"
          f"   -> {q['travel_improve']:+.1f}%")
    print("\n== optimality gap (200 trials, 3 agents / 4 tasks, vs brute force) ==")
    o = bench_optimality()
    print(f"  mean makespan gap above optimal: {o['mean_optimality_gap_pct']:.1f}%")
    print("\n== failure recovery (1000 trials, single random unit loss) ==")
    r = bench_recovery()
    print(f"  auto-recovered {r['auto_recovered_pct']:.1f}%   escalated {r['escalated_pct']:.1f}%")
