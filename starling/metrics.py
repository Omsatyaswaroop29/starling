"""Evaluation metrics, named as they are used in the MRTA literature.

  makespan        max over agents of route completion time  (mission duration)
  total_travel    sum of route lengths                       (energy proxy)
  optimality_gap  cost / optimal_cost - 1                    (allocation quality)
"""
from __future__ import annotations
import math
from itertools import permutations
from typing import Dict, List

from .domain import ZONES


def _route_time(start, ordered_zone_centers, speed=6.0) -> float:
    t, (x, y) = 0.0, start
    for (cx, cy) in ordered_zone_centers:
        t += math.hypot(cx - x, cy - y) / speed
        x, y = cx, cy
    return t


def route_costs(drones_by_id: Dict, paths: Dict[str, List[str]], tasks_by_id) -> Dict[str, float]:
    out = {}
    for aid, p in paths.items():
        d = drones_by_id[aid]
        centers = [(ZONES[tasks_by_id[tid].zone].cx, ZONES[tasks_by_id[tid].zone].cy) for tid in p]
        out[aid] = _route_time((d.x, d.y), centers)
    return out


def makespan(costs: Dict[str, float]) -> float:
    return max(costs.values()) if costs else 0.0


def total_travel(costs: Dict[str, float]) -> float:
    return sum(costs.values())


def brute_force_min_makespan(agents, tasks) -> float:
    """Optimal makespan for a small instance, by exhaustive assignment+ordering.
    Only tractable for tiny instances; used to report an optimality gap."""
    best = math.inf
    ids = [a.id for a in agents]

    def assign(idx, buckets):
        nonlocal best
        if idx == len(tasks):
            span = 0.0
            for a in agents:
                p = buckets[a.id]
                order_best = math.inf
                for perm in permutations(p):
                    centers = [(t.cx, t.cy) for t in perm]
                    order_best = min(order_best, _route_time((a.x, a.y), centers))
                span = max(span, order_best if p else 0.0)
            best = min(best, span)
            return
        t = tasks[idx]
        for a in agents:
            if t.cap in a.caps:
                buckets[a.id].append(t)
                assign(idx + 1, buckets)
                buckets[a.id].pop()

    assign(0, {i: [] for i in ids})
    return best
