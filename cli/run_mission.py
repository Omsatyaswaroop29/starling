"""Operator CLI. Parses intent, starts the mission, and streams live state to
the terminal as a flight-recorder view - so the whole loop is demoable with no
front-end. Run from the repo root after `make proto`:

    python -m cli.run_mission                       # default Midtown mission
    python -m cli.run_mission --nl "sweep the four blocks, thermal the collapse"
    python -m cli.run_mission --fault BRAVO         # inject a fault, then watch
"""
from __future__ import annotations

import argparse
import sys
import time

import grpc

import mission_pb2 as pb
import mission_pb2_grpc as rpc
from starling import intent

DEFAULT_NL = ("Sweep the four blocks of Midtown West, run thermal over the "
              "W 54th collapse, map the W 53rd-55th corridor, keep one on standby.")


def render(state) -> str:
    lines = [f"  phase: {state.phase:<10}  t+{state.elapsed:5.1f}s"]
    for d in state.drones:
        bar = "#" * int(d.battery // 10)
        cur = d.current_task or "-"
        lines.append(f"    {d.id:<8} {d.state:<8} bat[{bar:<10}] {d.battery:5.1f}%  task={cur}")
    done = sum(1 for t in state.tasks if t.status == "done")
    esc = sum(1 for t in state.tasks if t.status == "escalated")
    lines.append(f"    tasks: {done}/{len(state.tasks)} done"
                 + (f"   ESCALATED: {esc}" if esc else ""))
    for e in state.escalations:
        lines.append(f"    ! {e}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--addr", default="127.0.0.1:50051", help="orchestrator address")
    ap.add_argument("--nl", default=DEFAULT_NL, help="natural-language mission command")
    ap.add_argument("--spec", help="path to a mission spec JSON (overrides --nl)")
    ap.add_argument("--fault", help="inject a fault on this unit ~3s in")
    args = ap.parse_args()

    if args.spec:
        with open(args.spec) as fh:
            spec_json = fh.read()  # validated by the orchestrator against its fleet
    else:
        try:
            result = intent.parse(args.nl)  # the configured model if there is one, else the rules parser
        except intent.IntentError as e:
            sys.exit(f"could not turn that into a mission: {e}")
        if result.llm_error:
            print(f"model call failed ({result.llm_error}); used the rules parser instead", flush=True)
        print(f"intent parsed by: {result.parsed_by}", flush=True)
        spec_json = result.spec.model_dump_json()
    print("mission spec:", spec_json, flush=True)

    chan = grpc.insecure_channel(args.addr)
    stub = rpc.OrchestratorStub(chan)
    reply = stub.StartMission(pb.MissionSpecMsg(json=spec_json))
    if not reply.ok:
        sys.exit(f"orchestrator rejected the spec: {reply.error}")
    print(f"started: {reply.tasks} tasks\n", flush=True)

    injected = not args.fault
    start = time.time()
    for state in stub.StreamState(pb.StreamRequest(client="cli")):
        print("\033[2J\033[H" + render(state), flush=True)  # clear + redraw
        if not injected and time.time() - start > 3.0:
            stub.InjectFault(pb.FaultRequest(drone_id=args.fault))
            injected = True
        if state.phase in ("complete", "escalated"):
            print(f"\n  -- mission {state.phase} --", flush=True)
            break


if __name__ == "__main__":
    main()
