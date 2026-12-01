# STARLING

**Natural-language intent → multi-agent mission execution, with autonomous failure recovery and a real escalation boundary.**

You state the goal. The system decomposes it, assigns the fleet, and owns the problem from there: when a unit drops mid-mission it redistributes the work to the survivors on its own — and when a task genuinely *can't* be recovered, it escalates to a human instead of failing quietly.

> **Scope, stated plainly:** the fleet is **simulated**. The orchestration, heartbeat-based fault detection, dynamic reallocation, and escalation policy are **real** and are the point. This is the intelligence/coordination layer, not a flight stack — there is no PX4/ArduPilot/ROS or physics here, by design.

---

## Why it exists

A mission command like *"sweep the four blocks, run thermal over the collapse, map the corridor, keep one unit on standby"* is, underneath the drones, a distributed-systems problem: decompose intent, allocate across heterogeneous agents, detect loss, and re-plan under degradation without a human in the loop — until the moment a human *should* be in the loop. STARLING is a clean, testable take on that loop.

## Architecture

```
  natural language
        │
        ▼
  intent layer ............ LLM does intent→spec ONLY. Deterministic planner
        │ spec (JSON)       does allocation, so every assignment is explainable.
        ▼
  orchestrator (server) ... single source of truth. Plans, watches heartbeats,
        │                    reallocates or escalates on loss, streams state.
        │ gRPC: Register / Heartbeat / StartMission / InjectFault / StreamState
   ┌────┴────┬────────┬────────┐
   ▼         ▼        ▼        ▼
 ALPHA     BRAVO    CHARLIE   DELTA  ... independent agent processes. Execute
 (agent)   (agent)  (agent)   (agent)    locally, report telemetry, can die.
        │ MissionState stream
        ▼
  any subscriber (terminal CLI, or the React mission-control UI)
```

**Design position (deliberate):** the language model is confined to `intent → structured spec`. Allocation, recovery, and the recover-vs-escalate decision are deterministic, parameterized, and unit-tested — not left to a model's judgement. The gRPC contract (`proto/mission.proto`) is the integration seam, so this layer ports onto whatever runtime/language sits closer to real airframes.

### Research basis

Each element is grounded in established work rather than invented ad hoc:

- **Allocation** — a Consensus-Based Bundle Algorithm (CBBA; Choi, Brunet & How, *IEEE T-RO* 2009): capability-gated marginal-score bidding with consensus conflict resolution. Role assignment is *emergent* (thermal tasks are only biddable by thermal units), not hardcoded. The live orchestrator uses the complete-graph, one-hop form (`cbba()`); the timestamped multi-hop form (`cbba_decentralized()`) is implemented and tested over partial/peer-to-peer topologies (ring, bridge) — wiring it across the actual agent processes instead of one orchestrator is the next step.
- **Problem class** — ST-SR-TA in the Gerkey & Matarić MRTA taxonomy (*IJRR* 2004), with cross-schedule dependencies appearing under failure (Korsah, Stentz & Dias, *IJRR* 2013).
- **Intent** — propose-then-ground, after SayCan (Ahn et al., 2022): the model proposes, a deterministic feasibility/allocation layer disposes.
- **Fault detection** — crash failure detector (Chandra & Toueg, 1996) implemented via the φ-accrual adaptive suspicion level (Hayashibara et al., 2004), not a fixed timeout.
- **Escalation** — a transfer-of-control step under a humans-on-the-loop regime (Scerri, Pynadath & Tambe, 2002; Sheridan, 2011).

See `DESIGN.md` for the full element-by-element treatment and references.

### Measured results (`python -m bench`)

- CBBA vs nearest-free greedy (500 trials, 5 agents / 10 tasks): **−31.7% makespan, −9.9% total travel**.
- Mean makespan gap above brute-force optimal (200 trials, small instances): **12.4%** (well inside CBBA's worst-case guarantees).
- Graceful degradation under simultaneous unit loss: **1 loss → 100% auto-recovered; 2 → 84.5%; 3 → 48.2%**, with the remainder escalated precisely when a capability is exhausted.

**Failure model:** this is *field-level failover* (a unit is lost → its mission is redistributed or escalated), which is a different problem from the request-level resilience (retries, circuit breakers) you see in typical RPC services. The interesting logic lives in `policy.py` and `reallocator.py`.

## Layout

```
proto/mission.proto         gRPC service + messages
starling/domain.py          pure model: drones, tasks, zones, capabilities
starling/planner.py         spec -> tasks; baseline capability-aware allocation
starling/cbba.py            decentralized auction allocation + re-auction recovery (CBBA)
starling/policy.py          escalation policy: recover vs. escalate (the governance brain)
starling/reallocator.py     on unit loss: redistribute or escalate (baseline)
starling/world.py           deterministic execution sim (movement + progress)
starling/intent.py          NL -> spec (LLM optional; deterministic fallback)
starling/metrics.py         makespan / total-travel / optimality-gap metrics
starling/phi_accrual.py     adaptive failure detector (Hayashibara et al.)
bench.py                    CBBA vs greedy, optimality gap, recovery Monte Carlo
orchestrator/server.py      gRPC server + phi-accrual health-watch loop
agent/drone_agent.py        one process per unit; killable to simulate loss
cli/run_mission.py          start a mission + live terminal view
web/server.py               gRPC-to-browser bridge + live dashboard (localhost:8765)
tests/test_core.py          unit tests for the orchestration logic
tests/test_phi_accrual.py   unit tests for the failure detector
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make proto          # generate mission_pb2.py / mission_pb2_grpc.py
make test           # 22/22 — planner, CBBA, reallocation, policy, world, intent, phi-accrual
python -m bench     # CBBA vs greedy, optimality gap, recovery curve
```

Run the distributed system across processes:

```bash
# terminal 1
make orchestrator

# terminal 2  (launch the four units)
make agents

# terminal 3  (state the mission, watch it run)
python -m cli.run_mission

# terminal 4, optional - live browser view at http://localhost:8765
make dashboard
```

The dashboard renders the live fleet map and flight-recorder log, and lets you start a
mission or kill a unit from the browser instead of the CLI.

See the recovery and escalation paths:

```bash
# promote the reserve: kill the thermal unit, watch DELTA take over
python -m cli.run_mission --fault BRAVO

# force an escalation: with BRAVO already down, taking DELTA too leaves
# no thermal-capable unit -> the task escalates instead of failing silently
```

You can also just `Ctrl-C` an agent process, or let its battery reach zero — the orchestrator notices the missing heartbeat within ~2.5s and recovers.

Natural-language intent: the CLI uses a deterministic keyword parser by default; set `ANTHROPIC_API_KEY` and uncomment `anthropic` in `requirements.txt` to route `--nl` through a model (intent → spec only).

## What's tested

`make test` covers the parts that matter and runs with zero transport dependencies:
allocation correctness and conflict-freedom, **emergent role assignment** (the auction puts thermal work only on thermal-capable units), load spreading, reserve promotion on loss, **re-auction recovery** with escalation when a capability is exhausted, policy ranking, and a full mission run to completion. 22 tests across `tests/test_core.py` (8), `tests/test_cbba.py` (10) and `tests/test_phi_accrual.py` (4).

`make bench` reproduces the measured results above.

## The visual front-end

A React mission-control UI renders the live `StreamState` feed — the map, fleet roster, and flight-recorder log. It runs against this backend, or standalone with an in-browser sim for quick demos.
