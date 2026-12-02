# STARLING — Design & Research Basis

**Natural-language intent → decentralized multi-agent mission execution, with autonomous failure recovery and a principled human-escalation boundary.**

This document treats each element of the system as a design decision with a basis in the multi-robot-systems and distributed-systems literature, states what the "obvious side-project" version would have been, and what the research-grounded version is instead. Every reference is real and listed at the end.

> **Scope, stated plainly.** The fleet is *simulated*. The orchestration, allocation, fault detection, recovery, and escalation logic are *real* and are the contribution. There is no flight stack (no PX4/ArduPilot/ROS, no GNC, no aerodynamics) — by design. STARLING is the coordination/intelligence layer, the layer that sits *above* an airframe, and it is built so it ports onto a real one through a defined gRPC seam.

---

## 1. Problem formulation

Before any code, the problem is classified in the standard taxonomy so the design choices have a target.

In Gerkey & Matarić's taxonomy [1], STARLING is **ST–SR–TA**: each unit performs one task at a time (single-task robots), each task needs one unit (single-robot tasks), and assignment is time-extended (units hold ordered queues, not a one-shot snapshot). Under the comprehensive taxonomy of Korsah, Stentz & Dias [2], the nominal mission has **no dependencies**, but failure introduces **cross-schedule dependencies** — when a unit drops, the re-plan must respect what the survivors have already committed to. Naming the class matters: ST–SR–IA reduces to the optimal-assignment (Hungarian) problem, while the time-extended, dependency-bearing variant is NP-hard, which is exactly why a market-based heuristic with provable bounds (below) is the right tool rather than brute force.

*Side-project version:* "assign drones to jobs." *Grounded version:* a named MRTA class with known complexity, which dictates the algorithm choice.

---

## 2. Intent layer — propose, then ground

The natural-language command is turned into a structured mission spec by a language model, and **only** that. Allocation is never delegated to the model.

This is the SayCan principle [3]: the LLM supplies high-level semantic knowledge ("what should happen"), while a separate grounding layer decides "what is feasible and who does it." In SayCan the grounding is a learned affordance value function; here it is the deterministic planner of §3. The same propose-then-ground split underlies the grounded-planning line that follows SayCan (ProgPrompt [4], LLM-Planner [5]). Keeping the model on the intent side buys two things the airframe domain demands: every assignment is explainable and reproducible, and a malformed/hallucinated plan can't reach the fleet because the planner only accepts a typed spec.

Implementation: `starling/intent.py` calls the model with two tools, through a provider interface (`starling/providers.py`) so the step is not tied to one vendor: Claude through the Anthropic SDK with strict tool use, or any OpenAI-compatible endpoint, which covers Gemini, hosted open-weight models and a self-hosted one. `submit_mission_spec` has a schema that enumerates the zones, task types and units that exist, so a tool call cannot name anything else; `reject_command` gives the model a structured way to decline. The result then passes through the same typed validator as every other source of a spec (`starling/spec.py`), which enforces what a schema cannot (no duplicate tasks, not every unit on standby). A spec that fails there is sent back once with the exact problems. Every call is logged with latency, tokens, cost and outcome (`starling/llm_log.py`), and a failed call is surfaced to the operator before the deterministic keyword parser takes over; nothing falls back silently. The step is scored by an eval harness over 50 golden commands (`evals/`).

*Side-project version:* prompt the model to output drone commands directly. *Grounded version:* model→intent, deterministic layer→feasibility and allocation.

---

## 3. Allocation — decentralized auctions (CBBA)

This is the element that most distinguishes a research prototype from a demo, and it is why no unit is named anywhere in the allocation code (a test enforces that).

STARLING allocates with a **Consensus-Based Bundle Algorithm** (CBBA) [6], the standard decentralized market-based method for multi-UAV task allocation. Each unit builds a *bundle* by bidding the **marginal** score of inserting a task at the best position in its current route; the score is a time-discounted reward, which gives the diminishing-marginal-gain property CBBA needs for its guarantees. A consensus pass resolves conflicts — the highest bid per task wins, and any unit outbid on a bundle task releases that task and everything added after it. CBBA is *proven* to converge to a conflict-free assignment with bounded worst-case performance, and is robust to communication-topology variation [6]; its lineage is the auction-for-coordination line beginning with Gerkey & Matarić's "Sold!" [7] and the market-based survey of Dias et al. [8].

Two properties matter here. First, **roles are emergent**: thermal tasks are only *biddable* by thermal-capable units, so "the thermal unit covers the collapse" falls out of the auction instead of being written into an `if`. Second, the mechanism is **decentralized by construction**: `cbba()` is the one-hop/complete-graph case (what the orchestrator's live deployment uses today — every agent's bid is visible to every other agent in the same consensus pass); `cbba_decentralized()` is the timestamped multi-hop extension, where each agent exchanges bid state only with its direct neighbors in an arbitrary connected communication graph (a ring, a line, two cliques joined by a single bridge — anything short of a complete graph) and the assignment still converges, with capability-gating and conflict-freedom intact, over repeated rounds of neighbor-only gossip. The consensus rule is a logical-timestamp last-writer-wins scheme (bid as tiebreak) — a documented simplification of Choi et al.'s full per-agent timestamp-vector table that keeps the property that table exists for: a retraction (an agent releasing a task after being outbid) propagates across multiple hops instead of being stuck forever behind a stale-but-numerically-high remembered bid, which a naive max-bid gossip would get wrong.

Implementation: `starling/cbba.py` (`cbba` for the complete-graph case, `cbba_decentralized` + `ring_graph`/`bridge_graph` for the partial-graph case). Recovery reuses the same mechanism — a re-auction over the survivors (§5), and the decentralized re-auction is tested explicitly (reserve promotion over a ring once the only other thermal-capable unit is lost).

**Convergence, and a defect the benchmark found.** CBBA's guarantee assumes diminishing marginal gain: a task must not become more valuable to a unit as its bundle grows. A routing score violates that, because once a unit is already headed somewhere, the task next door gets cheaper and its marginal score rises. With raw marginal bids, two units can outbid and release each other indefinitely; the original implementation then exited at its iteration cap with tasks unassigned, which recovery reported as "no capable unit". The recovery benchmark's audit caught it (22 wrong escalations in 6,000 random recoveries). The fix is bid warping [14]: a unit still ranks tasks by true marginal score, but the bid it announces is capped at the bid of the task it added just before, so announced bids are non-increasing along every bundle. Both `cbba()` and `cbba_decentralized()` now do this, and raise rather than return a half-finished assignment if they fail to settle. Separately, a time-discounted bid decays towards zero on a very long route, so a task can go unbid for being low-value; the planner places any such task with whichever capable unit can fit it in soonest, so a task is left without an owner only when no bidding unit has the capability.

**What this is, and isn't, yet:** the *algorithm* now genuinely doesn't require a complete graph — that's the M6 gap this section is about. The *live deployment* still computes the auction in the orchestrator process rather than as separate per-agent gRPC peers passing messages over a real partial network; wiring `cbba_decentralized` into actual agent-to-agent RPCs is the remaining step from "the algorithm converges over a partial graph in tests" to "the deployment is decentralized," and is out of scope here (see Roadmap, M6.1).

**Measured (`python -m bench`):**

| Metric | CBBA | Greedy baseline | Result |
|---|---|---|---|
| Mean makespan (5 units / 10 tasks, 500 trials) | 133.9 s | 196.0 s | **−31.7%** |
| Mean total travel | 357.2 s | 396.6 s | **−9.9%** |
| Makespan gap vs brute-force optimal (3/4, 200 trials) | — | — | **12.4%** above optimal |

The greedy baseline is nearest-free assignment, a reasonable and common comparator. The 12.4% figure is a sanity check on instances small enough to brute-force (3 agents, 4 tasks). It is a makespan gap, which is not the objective CBBA's bound is stated for, so it does not verify that bound.

*Side-project version:* hardcoded role rules. *Grounded version:* an auction with emergent roles, a published convergence fix, an audit that found no conflicting or dropped assignment in thousands of runs, and a measured gap.

---

## 4. Execution model

Each unit runs a local execution loop (movement toward its task, work accrual, battery drain) and reports telemetry; the orchestrator never trusts a position it did not hear. The loop is deterministic (`starling/world.py`) so mission outcomes are reproducible and unit-testable. This mirrors the standard separation in fleet systems between on-board execution and off-board coordination, and it is what lets the orchestrator treat a unit as a black box that either heartbeats or doesn't.

---

## 5. Fault detection & recovery

**Detection.** A lost unit is detected by the **φ-accrual failure detector** [10] (`starling/phi_accrual.py`): each unit's own heartbeat inter-arrival history is fit to a distribution, and silence is scored as a continuous suspicion level φ(t) rather than a binary timeout. In the language of Chandra & Toueg's failure-detector theory [9], this still trades completeness against accuracy, but the tradeoff is now adaptive per unit instead of one global magic constant — a chronically jittery unit needs more sustained silence to trip the same φ threshold than a metronomic one does (the detector used in Cassandra and Akka). As in Akka, the first 2 s of any silence are forgiven before suspicion accrues (`ACCEPTABLE_PAUSE` in `orchestrator/server.py`). Without it, a host that stalled for under two seconds delayed every agent's heartbeats at once and three healthy units were written off together; because a lost unit never rejoins, a false alarm is expensive, and a regression test now covers that case. The cost is slower detection: a steady unit is declared lost after about 3.5 s of silence instead of about 1.5 s.

**Recovery.** When a unit is lost, its incomplete work is **re-auctioned over the survivors** using the same CBBA mechanism (§3). Recovery is therefore not a special-cased branch but the allocation algorithm run again on a smaller fleet — which is why it inherits conflict-freedom and emergent-role behavior for free. A reserve unit held out of the initial auction is simply a non-bidder that the re-auction can draw in, so "promote the reserve" also emerges rather than being scripted. Two details matter in practice. A survivor keeps the task it has already started, with its progress, and only the remaining work is re-auctioned around it. And the reserve is health-watched like every other unit, so a reserve that has died silently is never handed work.

**Measured (`python -m bench`): missions fully recovered without a person**

| Units lost | Built-in scenario (every ordered loss, exact) | Random worlds (2,000 each; 5 units, 10 tasks) |
|---|---|---|
| 1 | 100% (4 of 4) | 97.8% |
| 2 | 83.3% (10 of 12) | 89.8% |
| 3 | 50.0% (12 of 24) | 72.2% |

The built-in scenario has four units, so the cases can be enumerated and the figures are exact. Every outcome is audited: a task escalated although a live unit could do it, or a task not queued on exactly one capable unit, fails the run. There are none, so the missions that were not recovered are exactly those where a required capability was gone from the surviving fleet.

---

## 6. Escalation — adjustable autonomy

The recover-vs-escalate decision is the governance layer, and it is grounded in the human-autonomy literature, not improvised.

STARLING runs **humans-on-the-loop**: autonomous by default, with a supervisor it engages only when warranted [13]. The escalation itself is a **transfer-of-control** action in the sense of adjustable-autonomy theory (Scerri, Pynadath & Tambe [11]) and supervisory control (Sheridan [12]): the system cedes authority to a human exactly when its policy determines it cannot proceed safely on its own — here, when a task has no capable survivor, or the fleet falls below a configured minimum. The policy parameters are explicit (`starling/policy.py`) so the autonomy boundary is auditable rather than emergent-and-opaque. For autonomous agents acting in physical, populated space, *knowing when not to act on its own* is the safety-relevant property, and it is stated as policy, not buried in control flow.

*Side-project version:* "if it breaks, print an error." *Grounded version:* a parameterized transfer-of-control step under a named human-on-the-loop regime.

---

## 7. Evaluation methodology

A research prototype is judged by how it is measured, not only by what it does. STARLING ships a metrics module (`starling/metrics.py`) and a benchmark (`bench.py`) reporting the field-standard quantities: **makespan** (mission duration), **total travel** (energy proxy), **optimality gap** versus brute-force optimal on tractable instances, and a **failure-recovery curve** versus number of simultaneous losses. All numbers in this document are reproducible with `python -m bench`. The test suite separately asserts the qualitative invariants: conflict-freedom, convergence on a non-submodular instance, emergent role assignment, reserve promotion, and capability-exhaustion escalation. The intent step has its own evaluation (`make eval`): 50 golden commands scored by exact match, with the deterministic parser as the measured floor (21/50) and one recorded run of an open-weight model, gpt-oss-120b through Groq, at 49/50; that recording is in `evals/recorded/` and re-graded by the tests.

---

## 8. Architecture

```
  natural language
        │
        ▼
  intent layer (LLM = "say")          §2  SayCan-style propose
        │  typed mission spec (JSON)
        ▼
  planner / CBBA auction (= "can")    §3  decentralized, conflict-free
        │
        ▼
  orchestrator  ── heartbeat health-watch ──→ re-auction recovery   §5
        │                                       │
        │ gRPC: Register/Heartbeat/Start/InjectFault/StreamState
   ┌────┴──────┬──────────┬──────────┐         ▼
 unit       unit       unit       unit      escalation policy        §6
 (agent)    (agent)    (agent)    (agent)   (humans-on-the-loop)
        │ MissionState stream
        ▼
  dashboard / terminal CLI
```

---

## 9. Roadmap

| # | Milestone | Status | Research anchor |
|---|---|---|---|
| M1 | gRPC backend (orchestrator + agent processes) | done | Chandra–Toueg [9] |
| M2 | Heartbeat detection + recovery | done | [9] |
| M3 | CBBA allocation + re-auction recovery, as the live allocator | done | Choi et al. [6] |
| M4 | Benchmark with an outcome audit, metrics, tests | done | Gerkey [1], CBBA [6] |
| M5 | φ-accrual failure detector (adaptive timeout) | done | Hayashibara et al. [10] |
| M6 | Multi-hop consensus algorithm (partial-graph CBBA) | done as an algorithm | Choi et al. [6] |
| M7 | Typed spec validation; strict tool use for intent | done | SayCan [3] |
| M8 | Convergence under a non-submodular score (bid warping) | done | Johnson et al. [14] |
| M9 | Eval harness for intent; per-call logging of latency, tokens, cost | done | §7 |
| M10 | Dashboard streaming the real orchestrator state | done, local only | n/a |
| M6.1 | Run M6 across the agent processes over gRPC | not started | Choi et al. [6] |
| M11 | Escalation as a cost model rather than a rule | not started | Scerri–Tambe [11] |
| M12 | Task time windows and capacities | not started | Choi et al. [6] |

**M6 (done as an algorithm) / M6.1 (not started):** `cbba_decentralized()` proves the algorithm converges over a partial communication graph (ring, bridge topologies tested) with no central coordinator computing the consensus — the decentralized-coordination regime, same problem as V2V fleet coordination. What's left for M6.1 is purely deployment: today the orchestrator process still calls this function with full local visibility into every agent's state; making it real means each agent process runs its own slice of the algorithm and exchanges bid messages over gRPC with only its actual neighbors, which is a transport/wiring change, not an algorithm change.

Beyond this roadmap, a credible path to physical grounding is to keep this exact coordination layer and swap the `world` sim for a real flight stack behind the gRPC seam (e.g., a ROS 2 / PX4-SITL bridge) — explicitly out of scope here, but the seam is why it's feasible.

---

## 10. Honest limitations

The fleet is simulated; there is no perception, localization, aerodynamics, or safety certification. Nothing here has been deployed: it runs on one machine, mission state lives in the orchestrator's memory, and the gRPC and HTTP servers are unauthenticated and bind to localhost. The live system runs the auction in a single orchestrator; the partial-graph variant is tested as an algorithm but not run across the agent processes. CBBA's performance bound assumes diminishing marginal gain, which a routing score does not have; bid warping restores convergence, and the bound then holds with respect to the warped scores rather than the true ones [14]. The optimality gap is measured only on instances small enough to brute-force. The greedy baseline is a common comparator, not a strong one. The failure model is fail-stop (crash), not Byzantine. Escalation is a capability and headcount rule, a simpler instrument than the transfer-of-control cost model in [11]. The model path is tested through the real SDK with a faked transport; the README says whether it has yet been scored against the live API. None of these are hidden. They are the boundary between a coordination-layer prototype and a fielded system.

---

## References

[1] B. P. Gerkey and M. J. Matarić. "A formal analysis and taxonomy of task allocation in multi-robot systems." *Int. J. of Robotics Research*, 23(9):939–954, 2004.

[2] G. A. Korsah, A. Stentz, and M. B. Dias. "A comprehensive taxonomy for multi-robot task allocation." *Int. J. of Robotics Research*, 32(12):1495–1512, 2013.

[3] M. Ahn et al. "Do As I Can, Not As I Say: Grounding Language in Robotic Affordances." arXiv:2204.01691, 2022.

[4] I. Singh et al. "ProgPrompt: Generating situated robot task plans using large language models." *IEEE ICRA*, 11523–11530, 2023.

[5] C. H. Song et al. "LLM-Planner: Few-shot grounded planning for embodied agents with large language models." *IEEE/CVF ICCV*, 2998–3009, 2023.

[6] H.-L. Choi, L. Brunet, and J. P. How. "Consensus-Based Decentralized Auctions for Robust Task Allocation." *IEEE Trans. on Robotics*, 25(4):912–926, 2009.

[7] B. P. Gerkey and M. J. Matarić. "Sold!: Auction methods for multi-robot coordination." *IEEE Trans. on Robotics and Automation*, 18(5):758–768, 2002.

[8] M. B. Dias, R. Zlot, N. Kalra, and A. Stentz. "Market-Based Multirobot Coordination: A Survey and Analysis." *Proceedings of the IEEE*, 94(7):1257–1270, 2006.

[9] T. D. Chandra and S. Toueg. "Unreliable failure detectors for reliable distributed systems." *Journal of the ACM*, 43(2):225–267, 1996.

[10] N. Hayashibara, X. Défago, R. Yared, and T. Katayama. "The φ Accrual Failure Detector." *IEEE Symp. on Reliable Distributed Systems (SRDS)*, 66–78, 2004.

[11] P. Scerri, D. V. Pynadath, and M. Tambe. "Towards adjustable autonomy for the real world." *Journal of Artificial Intelligence Research*, 17:171–228, 2002.

[12] T. B. Sheridan. "Adaptive automation, level of automation, allocation authority, supervisory control, and adaptive control: Distinctions and modes of adaptation." *IEEE Trans. on Systems, Man, and Cybernetics – Part A*, 41(4):662–667, 2011.

[13] M. B. Dias et al. "Sliding autonomy for peer-to-peer human-robot teams." *Int. Conf. on Intelligent Autonomous Systems*, 332–341, 2008.

[14] L. Johnson, H.-L. Choi, S. Ponda, and J. P. How. "Allowing non-submodular score functions in distributed task allocation." *IEEE Conf. on Decision and Control (CDC)*, 4702–4708, 2012.
