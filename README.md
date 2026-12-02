# STARLING

[![ci](https://github.com/Omsatyaswaroop29/starling/actions/workflows/ci.yml/badge.svg)](https://github.com/Omsatyaswaroop29/starling/actions/workflows/ci.yml)

A plain-language command becomes a typed, validated spec. A deterministic auction (CBBA) decides
which unit does what. When a unit is lost the work is re-auctioned among the survivors, and
anything no surviving unit can do is handed to a person, with the reason.

**The fleet is simulated.** The planning, recovery and escalation logic is real, tested and benchmarked.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.svg">
  <img src="docs/architecture-light.svg" alt="A command goes to a language model, which writes a typed spec or refuses. The spec is validated, a CBBA auction allocates the work, and simulated units execute it. When heartbeats stop, a failure detector triggers a re-auction. A refused command, a rejected spec, or work no surviving unit can do goes to a person.">
</picture>

## How this maps to a supply chain

The control loop is the kind a supply-chain agent needs. The nouns differ.

| In STARLING (simulated fleet) | In a supply chain |
|---|---|
| An operator's command in plain language | A planner's instruction in plain language |
| A typed spec that may only name zones, tasks and units that exist | A structured request that may only name real SKUs, sites and lanes |
| A unit with capabilities (sweep, map, thermal) | A plant, co-manufacturer, 3PL or carrier with capabilities (a certified line, cold chain) |
| A task that needs one capability | A production order, transfer or shipment that needs one |
| The auction: a task goes only to a unit able to do it | Allocation: an order goes only to a site qualified for it |
| A unit held in reserve | Backup capacity |
| A unit stops sending heartbeats | A line goes down, or a carrier does not show |
| Re-auction, keeping work already in progress | Re-plan around the outage without undoing committed work |
| No capable unit is left, so a person is asked | No qualified site is left, so the planner is asked |

This is an analogy for the control loop, not a supply-chain model. There are no lead times, capacities,
costs or inventory here.

## Run it in under two minutes

Needs Python 3.10 or newer. No API key, no network after install.

```bash
git clone https://github.com/Omsatyaswaroop29/starling.git && cd starling
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m starling.demo
```

One run shows planning, recovery and the escalation boundary:

```text
command    "Sweep the four blocks, run thermal over the collapse, map the corridor, keep one on standby."
parsed by  rules parser  (no model configured; see "Choosing a model" in the README)
spec       6 tasks, reserve: DELTA  [schema-validated]

plan  (CBBA auction; no unit is named in the planner)
  ALPHA    T3 sweep@BLK-3  ->  T1 sweep@BLK-1
  BRAVO    T5 thermal@COLLAPSE  ->  T6 map@CORRIDOR
  CHARLIE  T4 sweep@BLK-4  ->  T2 sweep@BLK-2
  DELTA    held in reserve

t+   0.0s  mission start
t+   6.0s  LOST BRAVO  ->  re-auction over 3 surviving units
            T5 thermal@COLLAPSE  ->  DELTA  (reserve activated)
            T6 map@CORRIDOR  ->  DELTA  (reserve activated)
t+  31.6s  DONE T3 sweep@BLK-3 by ALPHA
t+  32.0s  DONE T4 sweep@BLK-4 by CHARLIE
t+  40.0s  LOST DELTA  ->  re-auction over 2 surviving units
            T5 thermal@COLLAPSE  ->  ESCALATED TO HUMAN: no thermal-capable unit available
            T6 map@CORRIDOR  ->  CHARLIE
t+  60.8s  DONE T1 sweep@BLK-1 by ALPHA
t+  61.2s  DONE T2 sweep@BLK-2 by CHARLIE
t+ 102.8s  DONE T6 map@CORRIDOR by CHARLIE
t+ 102.8s  mission ended

result     5/6 tasks done, 1 escalated
           needs a human decision: T5 thermal@COLLAPSE: no thermal-capable unit available
```

Times are simulated seconds; the run itself takes under a second. Try `--no-faults`,
`--lose CHARLIE@20`, or `--nl "map the corridor"`.

To watch it instead of reading it, `python -m starling.replay` writes `replay.html`: the same mission as an
animated page, with play, speed and scrub controls ([see it move](docs/replay.gif)).

## What is simulated, and what is not built

Read this before the results.

- **The fleet is simulated.** A unit is a point moving on a 2-D map with a battery counter. There is no
  hardware, sensor or flight stack. In distributed mode each unit is a separate OS process, which makes
  the failure handling real (you can `kill -9` one), but the work it does is not.
- **Nothing is deployed.** It has only ever run on one machine. Mission state lives in the orchestrator's
  memory, and restarting the orchestrator loses it.
- **Local only, no authentication.** The gRPC orchestrator and the dashboard bind to `127.0.0.1` and have
  no authentication and no TLS. Anyone who can reach the ports can start missions and mark units lost.
  Do not pass `--host 0.0.0.0` on a network you do not control.
- **One model, one run.** The model numbers below are a single recorded run of one open-weight model
  (gpt-oss-120b, through Groq), not an average and not a comparison. CI re-grades that recording but
  cannot repeat it. Claude has not been scored against the live API: its path is tested through the real
  SDK with the HTTP layer faked.
- **One coordinator.** The auction runs inside the orchestrator, which is a single point of failure. A
  variant that needs only neighbour-to-neighbour messages is implemented and tested as an algorithm
  (`cbba_decentralized`), but the agent processes do not run it.
- **A small, fixed world.** Four units, six zones and three task types are constants in
  `starling/domain.py`. The benchmark uses random worlds; the live system does not.
- **Crash failures only.** A unit either heartbeats or it does not. There is no handling of a unit that
  reports false data, or of a network partition. A lost unit is never taken back, so a false alarm
  costs the mission that unit; the detector forgives the first 2 s of silence for that reason, and a
  steady unit is written off after about 3.5 s.
- **Escalation is a rule, not a cost model.** Work is escalated when no surviving unit has the capability,
  or the fleet falls below a minimum size. The person is told; there is no approval workflow behind it.
- **The baseline is weak.** "Better than greedy" shows the auction behaves as the theory says. It is not
  a comparison with a tuned solver.

## What is measured

Every number here is printed by a command you can run. Seeds are fixed.

### Allocation and recovery: `python -m bench`

| Measure | Result |
|---|---|
| Makespan, CBBA vs. nearest-free greedy (500 random instances, 5 agents, 10 tasks) | 31.7% shorter |
| Total travel, same instances | 9.9% less |
| Makespan above brute-force optimal (200 random instances, 3 agents, 4 tasks) | 12.4% on average |

Missions fully recovered without a person, by number of units lost:

| Units lost | Built-in scenario (every ordered loss, exact) | Random worlds (2,000 each; 5 units, 10 tasks) |
|---|---|---|
| 1 | 100% (4 of 4) | 97.8% |
| 2 | 83.3% (10 of 12) | 89.8% |
| 3 | 50.0% (12 of 24) | 72.2% |

The benchmark audits every outcome. A task escalated although a live unit could do it, or a task not
queued on exactly one capable unit, fails the run. Across all 6,040 recoveries there are none of either.
In other words, the losses above are the unavoidable ones: the capability really was gone.

That audit found a real defect while this was being built. Raw CBBA bids are not monotone when travel is
shared between nearby tasks, so two units could outbid and release each other forever. The fix is bid
warping (Johnson, Choi, Ponda and How, IEEE CDC 2012); the regression test is a 2-unit, 4-task instance in
`tests/test_cbba.py`.

### Intent to spec: `make eval`

`evals/intent_cases.jsonl` holds 50 commands with the spec each should produce, or a refusal: canonical
phrasings, paraphrases, named zones, exclusions ("everything except block 4"), reserve requests, typos and
another language, requests for things that do not exist, and prompt injection. A case passes only on an
exact match of the task set and the standby set, or a refusal where one is expected.

| Parser | Pass | Canonical | Paraphrase | Named zones | Exclusions | Should refuse |
|---|---|---|---|---|---|---|
| Rules (deterministic keywords) | **21 / 50 (42%)** | 5 / 5 | 7 / 8 | 0 / 9 | 0 / 6 | 6 / 10 |
| gpt-oss-120b, open weights, via Groq (one recorded run) | **49 / 50 (98%)** | 5 / 5 | 8 / 8 | 9 / 9 | 6 / 6 | 10 / 10 |

The rules parser is the floor, and the table shows why a model is needed: it cannot tell "sweep block 2"
from "sweep the blocks", and it sweeps for "do not sweep". CI fails if it drops below 21.

The model row is one run on 2026-12-02, through Groq's free tier: 50 calls, 0 repair turns, 0 failed calls,
p50 latency 0.79 s, p95 1.5 s, 38,713 input and 9,709 output tokens. Cost is not recorded, because the
price table only covers Claude. Its one miss is a typo-and-repeat case, "Sweep block 1. Sweep block 1
again.", which the answer key reads as one sweep and the model refused as a duplicate task. Every answer
it gave is in [`evals/recorded/gpt-oss-120b-via-groq-2026-12-02.json`](evals/recorded/gpt-oss-120b-via-groq-2026-12-02.json),
and the tests re-grade that file against the current answer key. A model's output can change from run to
run, so this is a measurement, not a guarantee. To repeat it with your own Groq key:

```bash
export STARLING_PROVIDER=openai STARLING_BASE_URL=https://api.groq.com/openai/v1 STARLING_MODEL=openai/gpt-oss-120b
export OPENAI_API_KEY=...   # your Groq key
make eval-llm EVAL_PAUSE=8
```

`make eval-llm` runs the same cases through whichever model is configured (see
[Choosing a model](#choosing-a-model)). In that mode the rules fallback is off, so a failed model call is a
failed case. It also reports call count, repair turns, failure rate, p50 and p95 latency, tokens and cost,
which is what you need to compare one model with another on the same task. `make eval-llm-smoke` runs
three cases first, to check the key and the model id before spending quota.

A model run prints one line per case as it finishes and saves each result straight away. If it is
interrupted, or a free tier's quota runs out, nothing is lost: the same command continues where it
stopped. `make eval-report` then builds `evals/results/report.html`, one page comparing every run by
kind of command, with time per case and the failures of each.

### Every model call is logged

Each request to the model appends one JSON line to `logs/llm_calls.jsonl`, whether it succeeded or not:

| Field | Meaning |
|---|---|
| `ts`, `parse_id`, `attempt` | When, which command, and whether this was the first try or a repair turn |
| `provider`, `model`, `stop_reason` | What was called and why it stopped |
| `outcome` | `ok`, `rejected`, `schema_invalid`, `no_tool_call` or `api_error` |
| `latency_ms`, `input_tokens`, `output_tokens`, `retries` | Measured per call; `retries` counts rate-limit retries |
| `cost_usd` | From list prices, overridable; unknown is reported as unknown, never as zero |
| `error`, `command` | The failure detail, and the input that caused it |

`python -m starling.llm_log` prints the summary: calls, outcomes, failure rate, p50 and p95 latency,
tokens and cost.

## How the model is used

The model does one thing: turn a command into a spec. It never assigns units or plans routes.

- **Two tools, one of which is "no".** The model gets `submit_mission_spec`, whose schema enumerates the
  zones, task types and units that exist, and `reject_command`, a structured way to decline.
- **Validation after the model.** Whatever comes back goes through the same validator as every other
  source of a spec. It rejects anything the schema did not prevent, and rules a schema cannot express (no
  duplicate tasks, not every unit on standby).
- **One repair turn.** A spec that fails validation is sent back once with the exact problems.
- **No silent fallback.** If the call fails, the failure is logged, returned to the caller and shown to
  the operator, and the rules parser takes over. If the model refuses, that is final.

### Choosing a model

The intent step is not tied to one vendor. `starling/providers.py` has two implementations behind one
interface, selected from the environment:

| To use | Set | Default model |
|---|---|---|
| Claude | `ANTHROPIC_API_KEY` (and `pip install -r requirements-llm.txt`) | `claude-haiku-5-5` |
| Gemini | `GEMINI_API_KEY` | `gemini-3.8-flash` |
| A model on your own machine, via Ollama | `STARLING_PROVIDER=ollama` and `STARLING_MODEL` | none; you choose |
| Any OpenAI-compatible endpoint | `STARLING_BASE_URL` and `STARLING_MODEL` (`OPENAI_API_KEY` if it needs one) | none; you choose |

`STARLING_MODEL` overrides the default, and `STARLING_PROVIDER` picks one when several keys are set.

- **Claude** is called through the Anthropic SDK with `strict: true` tools, so the tool input is
  constrained to the schema while it is generated.
- **Everything else** goes through the OpenAI chat-completions API with function tools, using only the
  standard library. That covers Gemini, which Google offers a free tier for, hosted open-weight models,
  and a self-hosted model with no key at all. The local model must support tool calling.
- Rate limits and server errors are retried with backoff, honouring `Retry-After`. For a free tier with a
  per-minute limit, `make eval-llm EVAL_PAUSE=5` waits between cases.
- `STARLING_REASONING_EFFORT` (for example `low`) is passed to OpenAI-compatible endpoints that accept it.
  Thinking models can spend seconds reasoning before a tool call; the eval reports latency, so the
  trade-off can be measured rather than guessed.
- Small models are the starting point: this is extraction into a closed schema. The eval is how to check
  that choice instead of assuming it.

## Distributed mode and the dashboard

The same planner runs behind a gRPC orchestrator, with each unit as its own process.

```bash
pip install -r requirements.txt
make live                # orchestrator, four unit processes and the dashboard; Ctrl+C stops all of it
```

It opens http://127.0.0.1:8765. Press Start mission there, or run
`python -m cli.run_mission --nl "sweep the blocks"`. To lose a unit for real, kill its process: `make live`
prints each unit's process id, and `kill -9 <pid>` is all it takes. The orchestrator's φ-accrual failure
detector notices the missing heartbeats (after about 3.5 s) and recovers; nothing tells it the unit is gone.

To run the pieces separately, each in its own terminal: `make orchestrator`, `make agents`,
`make dashboard`.

![A recorded mission playing back: three units fly to their zones, one is lost and the reserve takes over its work, a second is lost and the thermal task moves to a panel that says it needs a person, and the remaining tasks finish.](docs/replay.gif)

That recording is the replay page, which is the dashboard itself fed recorded frames instead of a live
orchestrator. Units glide between reported positions, leave a trail, and show a dashed line to where they
are headed; each zone shows the progress of its tasks along its lower edge.

Both servers are for local use only. See the limitations above.

## Tests and CI

`make check` runs what CI runs on Python 3.10, 3.12 and 3.13: lint, 197 tests, a benchmark smoke run, the
eval gate and the demo.

- The planner, auction, recovery, escalation policy and failure detector are tested directly, including
  a property check over 600 random two-loss recoveries.
- The spec validator is tested on every rejection reason.
- The model path runs through the real Anthropic SDK with only the HTTP transport replaced: a valid
  tool call, a refusal, a repaired spec, an API error and a text-only reply.
- The OpenAI-compatible provider is tested over real HTTP against a local server: the request shape, the
  same reply cases, malformed arguments, rate-limit retries and an unreachable endpoint.
- Five tests run the orchestrator and four agents over real gRPC, and twelve run the dashboard over real
  HTTP.
- The replay recording is checked against the demo: same events, units that never move faster than the
  simulation allows, and a page that loads nothing from anywhere else.
- The eval harness is itself tested: gold specs validate, a perfect parser scores 100%, and a crashing
  one fails every case.
- This README is tested. `tests/test_readme.py` re-derives the demo output, the benchmark and eval
  figures and the test count from the code, so a stale number fails the build.

## Layout

```text
starling/            the core, with no network code
  spec.py            typed mission spec and validation
  intent.py          command -> spec: a model with two tools, and the rules parser
  providers.py       Claude, and any OpenAI-compatible endpoint (Gemini, hosted or local open models)
  llm_log.py         JSONL log of every model call
  planner.py         spec -> tasks -> allocation; recovery after a loss
  cbba.py            the CBBA auction, and the neighbour-gossip variant
  policy.py          when to stop and ask a person
  phi_accrual.py     heartbeat failure detector
  world.py           the simulation step
  demo.py            the quickstart
  replay.py          the same mission recorded as an animated page
orchestrator/        gRPC server: plans, watches heartbeats, recovers, streams state
agent/               one simulated unit per process
cli/                 start a mission from the terminal; `live.py` runs the whole system at once
web/                 dashboard: an HTTP bridge and one page, shared with the replay
evals/               golden cases and the eval runner
bench.py             allocation and recovery benchmarks
proto/               the gRPC contract
tests/               197 tests
docs/                design notes with references, and the diagram source
```

The reasoning behind each piece, with references, is in [docs/DESIGN.md](docs/DESIGN.md).

## License

MIT
