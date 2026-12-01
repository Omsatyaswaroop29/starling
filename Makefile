PY ?= python3

.PHONY: install install-dev demo proto test lint bench eval eval-llm check orchestrator agents stop-agents dashboard clean

install:
	$(PY) -m pip install -r requirements.txt

# adds the Anthropic SDK, pytest and ruff
install-dev:
	$(PY) -m pip install -r requirements-dev.txt

# the whole loop in one process, about a second, no key and no network
demo:
	$(PY) -m starling.demo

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

# same cases through Claude. Needs ANTHROPIC_API_KEY. Model: STARLING_MODEL (default claude-haiku-5-5).
eval-llm:
	$(PY) -m evals.run_intent_eval --parser llm --json evals/results/llm.json
	@echo
	$(PY) -m starling.llm_log

# everything CI runs
check: lint test bench eval demo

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
