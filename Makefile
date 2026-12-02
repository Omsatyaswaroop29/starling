# use the project's virtual environment when there is one, so targets work without activating it
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: install install-dev demo replay live proto test lint bench eval eval-llm eval-llm-smoke eval-report check orchestrator agents stop-agents dashboard clean

install:
	$(PY) -m pip install -r requirements.txt

# adds the Anthropic SDK, pytest and ruff
install-dev:
	$(PY) -m pip install -r requirements-dev.txt

# the whole loop in one process, about a second, no key and no network
demo:
	$(PY) -m starling.demo

# the same mission as an animated page: units fly, one drops out, work moves, one task needs a person
replay:
	$(PY) -m starling.replay

# generate gRPC stubs (mission_pb2.py, mission_pb2_grpc.py) at repo root
proto:
	$(PY) -m grpc_tools.protoc -I proto \
		--python_out=. --grpc_python_out=. proto/mission.proto

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .

bench:
	$(PY) -m bench

# intent -> spec eval on the deterministic rules parser (no key needed).
# RULES_BASELINE is its measured pass rate; the run fails if a change makes it worse.
RULES_BASELINE ?= 0.42
eval:
	$(PY) -m evals.run_intent_eval --min-pass $(RULES_BASELINE)

# same cases through a language model. Configure one first (see starling/providers.py):
#   ANTHROPIC_API_KEY                                  Claude
#   GEMINI_API_KEY                                     Gemini (a free key from Google AI Studio works)
#   STARLING_PROVIDER=ollama STARLING_MODEL=<model>    a model running on this machine, no key
# EVAL_PAUSE waits between cases; free tiers are limited per minute, e.g. `make eval-llm EVAL_PAUSE=5`.
# Results go to evals/results/<provider-model-settings>.json, one file per configuration.
# Each case is printed and saved as it finishes; an interrupted run continues where it stopped.
EVAL_PAUSE ?= 0
eval-llm:
	$(PY) -m evals.run_intent_eval --parser llm --pause $(EVAL_PAUSE) --json evals/results/ --resume
	@echo
	$(PY) -m starling.llm_log

# three cases only: check the key, the model id and the request shape before spending quota
eval-llm-smoke:
	$(PY) -m evals.run_intent_eval --parser llm --limit 3 --pause $(EVAL_PAUSE)

# one HTML page comparing every run in evals/results/ (the rules baseline is added if it is not there yet)
eval-report:
	$(PY) -m evals.run_intent_eval --json evals/results/ --quiet > /dev/null
	$(PY) -m evals.report
	@echo "open evals/results/report.html"

# everything CI runs
check: lint test bench eval demo

# the whole live system in one terminal: orchestrator, four unit processes and the dashboard.
# Ctrl+C stops all of it. Then open http://127.0.0.1:8765
live: proto
	$(PY) -m cli.live --open

# the same pieces one at a time, each in its own terminal
orchestrator:
	$(PY) -m orchestrator.server

# live browser view of the fleet - open http://127.0.0.1:8765
dashboard:
	$(PY) -m web.server

# convenience: launch all four agents in the background
agents:
	$(PY) -m agent.drone_agent ALPHA &
	$(PY) -m agent.drone_agent BRAVO &
	$(PY) -m agent.drone_agent CHARLIE &
	$(PY) -m agent.drone_agent DELTA &

stop-agents:
	-pkill -f "agent.drone_agent"

clean:
	rm -f mission_pb2.py mission_pb2_grpc.py
	find . -name __pycache__ -type d -exec rm -rf {} +
