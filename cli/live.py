"""Start the whole live system with one command: the orchestrator, the four
unit processes and the dashboard. Ctrl+C stops all of them, and so does
`kill <pid>` of this launcher.

    python -m cli.live            # then open http://127.0.0.1:8765
    python -m cli.live --open     # and open the browser for you

Each unit is its own OS process, and its process id is printed. To lose a unit
for real, kill that process (kill -9 <pid>): nothing tells the orchestrator, its
failure detector has to notice the missing heartbeats.

Everything binds to 127.0.0.1 and nothing is authenticated: local use only.
"""
from __future__ import annotations

import argparse
import signal
import socket
import subprocess
import sys
import time
import webbrowser

from starling.domain import DRONE_DEFS

HOST = "127.0.0.1"


def port_open(port: int, host: str = HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def wait_for_port(port: int, timeout: float = 15.0, alive=lambda: True) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if port_open(port):
            return True
        if not alive():
            return False
        time.sleep(0.1)
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the orchestrator, four units and the dashboard together.")
    ap.add_argument("--grpc-port", type=int, default=50051)
    ap.add_argument("--port", type=int, default=8765, help="dashboard port")
    ap.add_argument("--open", action="store_true", help="open the dashboard in a browser once it is up")
    args = ap.parse_args(argv)

    for port, what in ((args.grpc_port, "an orchestrator"), (args.port, "a dashboard")):
        if port_open(port):
            print(f"port {port} is already in use: is {what} still running? Stop it first "
                  "(Ctrl+C in its terminal, or `make stop-agents` for stray units).", file=sys.stderr)
            return 2

    # A shell starts a background job with Ctrl+C ignored, and `kill` sends SIGTERM, which would
    # end this process without running the cleanup below. Both must stop the whole tree.
    def stop(signum, frame):
        raise KeyboardInterrupt

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        return _run(args)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _run(args) -> int:
    addr = f"{HOST}:{args.grpc_port}"
    procs: list[tuple[str, subprocess.Popen]] = []

    def start(name: str, *module_and_args: str) -> subprocess.Popen:
        proc = subprocess.Popen([sys.executable, "-m", *module_and_args])
        procs.append((name, proc))
        return proc

    try:
        orch = start("orchestrator", "orchestrator.server", "--port", str(args.grpc_port))
        if not wait_for_port(args.grpc_port, alive=lambda: orch.poll() is None):
            print("the orchestrator did not start. If it says the gRPC stubs are missing, run `make proto`.",
                  file=sys.stderr)
            return 1
        units = [start(unit, "agent.drone_agent", unit, "--addr", addr) for unit, *_ in DRONE_DEFS]
        dash = start("dashboard", "web.server", "--port", str(args.port), "--orch", addr)
        if not wait_for_port(args.port, alive=lambda: dash.poll() is None):
            print("the dashboard did not start.", file=sys.stderr)
            return 1

        url = f"http://{HOST}:{args.port}"
        pids = "   ".join(f"{name} {proc.pid}" for (name, _), proc in zip(procs[1:-1], units, strict=True))
        print(f"\nSTARLING is running. Open {url} and press Start mission.\n"
              f"unit process ids:  {pids}\n"
              "lose a unit for real with `kill -9 <pid>`, or use Simulate loss on the page.\n"
              "Ctrl+C here stops everything.\n", flush=True)
        if args.open:
            webbrowser.open(url)

        while True:
            # a unit dying is part of the demonstration; the orchestrator or the dashboard dying is not
            for name, proc in (procs[0], procs[-1]):
                if proc.poll() is not None:
                    print(f"the {name} stopped (exit code {proc.returncode}); shutting the rest down.", file=sys.stderr)
                    return 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nstopping…", flush=True)
        return 0
    finally:
        for _, proc in reversed(procs):
            if proc.poll() is None:
                proc.terminate()
        for _, proc in procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
