.PHONY: proto test orchestrator agents dashboard clean

# generate gRPC stubs (mission_pb2.py, mission_pb2_grpc.py) at repo root
proto:
	python -m grpc_tools.protoc -I proto \
		--python_out=. --grpc_python_out=. proto/mission.proto

test:
	python -m tests.test_core
	python -m tests.test_cbba
	python -m tests.test_phi_accrual

bench:
	python -m bench

orchestrator:
	python -m orchestrator.server

# live browser view of the fleet - open http://localhost:8765
dashboard:
	python -m web.server

# convenience: launch all four agents in the background
agents:
	python -m agent.drone_agent ALPHA &
	python -m agent.drone_agent BRAVO &
	python -m agent.drone_agent CHARLIE &
	python -m agent.drone_agent DELTA &

clean:
	rm -f mission_pb2.py mission_pb2_grpc.py
	find . -name __pycache__ -type d -exec rm -rf {} +
