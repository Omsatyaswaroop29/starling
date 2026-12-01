"""Decentralized task allocation via a Consensus-Based Bundle Algorithm (CBBA).

Reference:
  H.-L. Choi, L. Brunet, J. P. How, "Consensus-Based Decentralized Auctions
  for Robust Task Allocation," IEEE Transactions on Robotics, 25(4):912-926, 2009.

Each agent greedily builds a bundle by bidding the *marginal* score of inserting
a task at its best position in its current path (a diminishing-marginal-gain
score, here a time-discounted reward). A consensus pass resolves conflicts: the
highest bid per task wins, and any agent outbid on a bundle task releases that
task and everything added after it. On a complete communication graph (which the
orchestrator provides) one-hop consensus reaches the global maximum immediately;
the timestamped multi-hop update rules of Choi et al. are the extension for the
partial / peer-to-peer comms regime.

Role assignment is *emergent*: thermal tasks are only biddable by thermal-capable
units, so the "thermal -> thermal unit" outcome falls out of the auction rather
than being hardcoded.

Convergence. CBBA's guarantee needs bids that never rise as a bundle grows
(diminishing marginal gain). A routing score does not have that property: once a
unit is already going somewhere, the task next door becomes cheaper, so its
marginal score goes UP. Bidding raw marginals makes two units outbid and release
each other indefinitely. The fix is bid warping:

  L. Johnson, H.-L. Choi, S. Ponda, J. P. How, "Allowing Non-Submodular Score
  Functions in Distributed Task Allocation," IEEE CDC, 4702-4708, 2012.

A unit still RANKS tasks by true marginal score, but the bid it announces is
capped at the bid of the task it added just before. Announced bids are then
non-increasing along every bundle, which restores convergence. If either
auction still fails to settle it raises AuctionDidNotConverge; it never returns
a half-finished assignment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .domain import Capability

LAMBDA = 0.012     # time-discount on reward (diminishing marginal gain)
SPEED = 6.0
EPS = 1e-9         # a bid must beat the standing one by more than float noise


class AuctionDidNotConverge(RuntimeError):
    """The auction hit its iteration cap while bids were still changing."""
REWARD = {Capability.SWEEP: 10.0, Capability.MAP: 12.0, Capability.THERMAL: 20.0}


@dataclass
class Bidder:
    id: str
    caps: frozenset
    x: float
    y: float
    speed: float = SPEED


@dataclass
class AuctionTask:
    id: str
    cap: Capability
    cx: float
    cy: float
    reward: float


def _capable(a: Bidder, t: AuctionTask) -> bool:
    return t.cap in a.caps


def _path_score(path: list[str], a: Bidder, tk: dict[str, AuctionTask]) -> float:
    t, x, y, s = 0.0, a.x, a.y, 0.0
    for jid in path:
        j = tk[jid]
        t += math.hypot(j.cx - x, j.cy - y) / a.speed
        s += j.reward * math.exp(-LAMBDA * t)
        x, y = j.cx, j.cy
    return s


def _best_insertion(path: list[str], a: Bidder, jid: str, tk: dict[str, AuctionTask]) -> tuple[float, int]:
    base = _path_score(path, a, tk)
    best, best_pos = -math.inf, 0
    for pos in range(len(path) + 1):
        cand = path[:pos] + [jid] + path[pos:]
        sc = _path_score(cand, a, tk)
        if sc > best:
            best, best_pos = sc, pos
    return best - base, best_pos  # marginal gain, insertion index


def cbba(agents: list[Bidder], tasks: list[AuctionTask], bundle_limit: int | None = None,
         max_iters: int = 200) -> tuple[dict[str, str | None], dict[str, list[str]]]:
    """Return (assignment task_id->agent_id|None, path agent_id->[task_id...])."""
    tk = {t.id: t for t in tasks}
    y: dict[str, float] = {t.id: 0.0 for t in tasks}        # winning bid per task
    z: dict[str, str | None] = {t.id: None for t in tasks}  # winner per task
    bundle: dict[str, list[str]] = {a.id: [] for a in agents}
    path: dict[str, list[str]] = {a.id: [] for a in agents}
    announced: dict[str, list[float]] = {a.id: [] for a in agents}  # warped bid per bundle slot
    L = bundle_limit or len(tasks)

    for _ in range(max_iters):
        changed = False

        # ---- phase 1: bundle construction ----
        for a in agents:
            while len(bundle[a.id]) < L:
                cap = announced[a.id][-1] if announced[a.id] else math.inf
                pick = None  # (marginal, warped bid, task_id, pos)
                for t in tasks:
                    if t.id in bundle[a.id] or not _capable(a, t):
                        continue
                    m, pos = _best_insertion(path[a.id], a, t.id, tk)
                    bid = min(m, cap)  # bid warping: never announce more than the previous slot
                    if bid > y[t.id] + EPS and (pick is None or m > pick[0]):
                        pick = (m, bid, t.id, pos)
                if pick is None:
                    break
                _, bid, jid, pos = pick
                path[a.id].insert(pos, jid)
                bundle[a.id].append(jid)
                announced[a.id].append(bid)
                y[jid], z[jid] = bid, a.id
                changed = True

        # ---- phase 2: consensus / conflict resolution (complete graph) ----
        for a in agents:
            rel = next((k for k, jid in enumerate(bundle[a.id]) if z[jid] != a.id), None)
            if rel is None:
                continue
            for jid in bundle[a.id][rel:]:
                if z[jid] == a.id:          # release my own downstream tasks
                    z[jid], y[jid] = None, 0.0
            bundle[a.id] = bundle[a.id][:rel]
            announced[a.id] = announced[a.id][:rel]
            path[a.id] = []                 # rebuild path from surviving bundle
            for jid in bundle[a.id]:
                _, pos = _best_insertion(path[a.id], a, jid, tk)
                path[a.id].insert(pos, jid)
            changed = True

        if not changed:
            return {t.id: z[t.id] for t in tasks}, path

    raise AuctionDidNotConverge(f"no stable assignment after {max_iters} iterations")


def _better(clk_a: int, z_a, y_a: float, clk_b: int, z_b, y_b: float) -> bool:
    """Should candidate B replace A in an agent's belief about one task?

    A logical-timestamp last-writer-wins rule, bid as tiebreak: whichever side
    has the strictly newer clock for *this task* wins outright, including a
    release (z=None) - this is what lets a retraction propagate multiple hops
    instead of being stuck forever behind a stale-but-numerically-high bid that
    a pure max-bid consensus would keep relaying. Equal clocks (a fresh
    conflict reaching two neighbors at once) fall back to bid, then agent id,
    so every agent applying the same rule converges on the same winner."""
    if clk_b != clk_a:
        return clk_b > clk_a
    if z_b == z_a:
        return False
    if y_b != y_a:
        return y_b > y_a
    return (z_b or "") < (z_a or "")


def cbba_decentralized(agents: list[Bidder], tasks: list[AuctionTask], graph: dict[str, list[str]],
                        bundle_limit: int | None = None, max_rounds: int = 300
                        ) -> tuple[dict[str, str | None], dict[str, list[str]]]:
    """CBBA over a partial communication graph - the multi-hop extension of
    `cbba()` (Choi et al. [6], the timestamped consensus regime; `cbba()` above
    is the one-hop/complete-graph case the paper shows converges immediately).

    Each agent only exchanges its bid state with its direct neighbors in
    `graph` (need not be complete - a ring, a line, or any connected topology
    works); information then reaches the rest of the network over multiple
    rounds. Each agent keeps its OWN (y, z) belief per task plus a logical
    clock that advances whenever that belief actually changes (won, released,
    or adopted from a neighbor); `_better` is the consensus rule neighbors use
    to decide whose belief to keep. This is a simplification of the paper's
    full per-agent timestamp-vector table - it keeps the property that table
    exists for (retractions propagate, not just rising bids) while staying
    auditable; see DESIGN.md M6 for the honest scope note.

    graph: agent_id -> list of agent_ids it can directly exchange with. Must
    be connected for the auction to converge to the same result as `cbba()`.
    Returns the same (assignment, path) shape as `cbba()`.
    """
    tk = {t.id: t for t in tasks}
    by_id = {a.id: a for a in agents}
    agent_ids = [a.id for a in agents]
    L = bundle_limit or len(tasks)

    y = {aid: {t.id: 0.0 for t in tasks} for aid in agent_ids}
    z: dict[str, dict[str, str | None]] = {aid: {t.id: None for t in tasks} for aid in agent_ids}
    clk = {aid: {t.id: 0 for t in tasks} for aid in agent_ids}
    bundle: dict[str, list[str]] = {aid: [] for aid in agent_ids}
    path: dict[str, list[str]] = {aid: [] for aid in agent_ids}
    announced: dict[str, list[float]] = {aid: [] for aid in agent_ids}
    tick = 0
    settled = False

    for _ in range(max_rounds):
        changed = False
        tick += 1

        # ---- phase 1: bundle construction, against each agent's own belief ----
        for aid in agent_ids:
            a = by_id[aid]
            while len(bundle[aid]) < L:
                cap = announced[aid][-1] if announced[aid] else math.inf
                pick = None
                for t in tasks:
                    if t.id in bundle[aid] or not _capable(a, t):
                        continue
                    m, pos = _best_insertion(path[aid], a, t.id, tk)
                    bid = min(m, cap)  # bid warping, as in cbba()
                    if bid > y[aid][t.id] + EPS and (pick is None or m > pick[0]):
                        pick = (m, bid, t.id, pos)
                if pick is None:
                    break
                _, bid, jid, pos = pick
                path[aid].insert(pos, jid)
                bundle[aid].append(jid)
                announced[aid].append(bid)
                y[aid][jid], z[aid][jid], clk[aid][jid] = bid, aid, tick
                changed = True

        # ---- phase 2: release downstream tasks if outbid in this agent's own belief ----
        for aid in agent_ids:
            a = by_id[aid]
            rel = next((k for k, jid in enumerate(bundle[aid]) if z[aid][jid] != aid), None)
            if rel is None:
                continue
            for jid in bundle[aid][rel:]:
                if z[aid][jid] == aid:
                    z[aid][jid], y[aid][jid], clk[aid][jid] = None, 0.0, tick
            bundle[aid] = bundle[aid][:rel]
            announced[aid] = announced[aid][:rel]
            path[aid] = []
            for jid in bundle[aid]:
                _, pos = _best_insertion(path[aid], a, jid, tk)
                path[aid].insert(pos, jid)
            changed = True

        # ---- phase 3: neighbor-only gossip consensus (the partial-graph part) ----
        for aid in agent_ids:
            for nid in graph.get(aid, ()):
                if nid == aid or nid not in z:
                    continue
                for t in tasks:
                    jid = t.id
                    if _better(clk[aid][jid], z[aid][jid], y[aid][jid],
                               clk[nid][jid], z[nid][jid], y[nid][jid]):
                        z[aid][jid], y[aid][jid], clk[aid][jid] = z[nid][jid], y[nid][jid], clk[nid][jid]
                        changed = True

        if not changed:
            settled = True
            break

    if not settled:
        raise AuctionDidNotConverge(f"no stable assignment after {max_rounds} rounds")

    # converged state is unanimous; take each task's most-recently-updated belief
    assignment = {}
    for t in tasks:
        owner, best_clk = None, -1
        for aid in agent_ids:
            if clk[aid][t.id] > best_clk:
                best_clk, owner = clk[aid][t.id], z[aid][t.id]
        assignment[t.id] = owner
    return assignment, {aid: list(path[aid]) for aid in agent_ids}


def ring_graph(agent_ids: list[str]) -> dict[str, list[str]]:
    """A connected-but-incomplete topology: each agent only talks to its two
    ring neighbors, never the whole fleet. Use this (or any other connected
    graph) with `cbba_decentralized` to exercise the multi-hop, no-central-node
    regime instead of the orchestrator-mediated complete graph."""
    n = len(agent_ids)
    return {aid: [agent_ids[(i - 1) % n], agent_ids[(i + 1) % n]] for i, aid in enumerate(agent_ids)}


def bridge_graph(agent_ids: list[str]) -> dict[str, list[str]]:
    """Two cliques joined by a single bridge edge - the sharpest test of
    multi-hop propagation: everything left of the bridge must cross it to
    reach everything on the right, with no shortcut."""
    n = len(agent_ids)
    mid = n // 2
    left, right = agent_ids[:mid], agent_ids[mid:]
    g = {aid: [o for o in left if o != aid] for aid in left}
    g.update({aid: [o for o in right if o != aid] for aid in right})
    if left and right:
        g[left[-1]] = g[left[-1]] + [right[0]]
        g[right[0]] = g[right[0]] + [left[-1]]
    return g
