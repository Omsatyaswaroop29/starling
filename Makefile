PY ?= python3

.PHONY: proto test lint bench check orchestrator agents dashboard clean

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

# everything CI runs
check: lint test bench

orchestrator:
	$(PY) -m orchestrator.server

# live browser view of the fleet - open http://localhost:8765
dashboard:
	$(PY) -m web.server

# convenience: launch all four agents in the background
agents:
	$(PY) -m agent.drone_agent ALPHA &
	$(PY) -m agent.drone_agent BRAVO &
	$(PY) -m agent.drone_agent CHARLIE &
	$(PY) -m agent.drone_agent DELTA &

clean:
	rm -f mission_pb2.py mission_pb2_grpc.py
	find . -name __pycache__ -type d -exec rm -rf {} +
