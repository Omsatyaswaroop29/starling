"""Browser dashboard for STARLING. Browsers cannot speak gRPC, so this bridges
the orchestrator's StreamState feed to plain HTTP/JSON and serves one static
page: fleet map, what needs a person, units, tasks and the event log, plus two
operator actions (start a mission, simulate the loss of a unit).

Run from the repo root, with the orchestrator and agents already up:
    python -m web.server
Then open http://127.0.0.1:8765

Local-only by default: it binds to 127.0.0.1 and has no authentication. Anyone
who can reach the port can start missions and mark units lost.
"""
from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import grpc

import mission_pb2 as pb
import mission_pb2_grpc as rpc
from starling import intent
from starling.domain import DRONE_DEFS, ZONES

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_ORCH = "127.0.0.1:50051"
MAX_BODY = 16 * 1024
INDEX = Path(__file__).parent / "static" / "index.html"
EMPTY = {"phase": "idle", "drones": [], "tasks": [], "escalations": [], "elapsed": 0.0, "log": []}


class Bridge:
    """Holds the latest MissionState as JSON-ready data and relays operator actions."""

    def __init__(self, orch_addr: str = DEFAULT_ORCH):
        self.orch_addr = orch_addr
        self._lock = threading.Lock()
        self._latest = dict(EMPTY)
        self._connected = False
        self._stop = threading.Event()
        self._channel = grpc.insecure_channel(orch_addr)
        self._stub = rpc.OrchestratorStub(self._channel)

    def start(self) -> None:
        threading.Thread(target=self._follow, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self._channel.close()

    def _follow(self) -> None:
        """Keep the latest state fresh; if the orchestrator is not up yet, keep trying."""
        while not self._stop.is_set():
            try:
                for state in self._stub.StreamState(pb.StreamRequest(client="web-dashboard")):
                    if self._stop.is_set():
                        return
                    snapshot = {
                        "phase": state.phase,
                        "elapsed": state.elapsed,
                        "drones": [{"id": d.id, "state": d.state, "battery": d.battery, "x": d.pos.x, "y": d.pos.y,
                                    "current_task": d.current_task} for d in state.drones],
                        "tasks": [{"id": t.id, "type": t.type, "zone": t.zone, "status": t.status,
                                   "assigned_to": t.assigned_to, "progress": t.progress} for t in state.tasks],
                        "escalations": list(state.escalations),
                        "log": list(state.log),
                    }
                    with self._lock:
                        self._latest, self._connected = snapshot, True
            except (grpc.RpcError, ValueError):  # ValueError: the channel was closed under us at shutdown
                pass
            with self._lock:
                self._connected = False
            self._stop.wait(1.0)

    def snapshot(self) -> dict:
        with self._lock:
            return {**self._latest, "connected": self._connected, "orchestrator": self.orch_addr}

    def start_mission(self, command: str) -> tuple[int, dict]:
        """Returns (HTTP status, body). A blank command starts the built-in default mission."""
        spec_json, source, note = "", "default", None
        if command.strip():
            try:
                result = intent.parse(command)
            except intent.IntentError as e:
                return 400, {"ok": False, "error": str(e)}
            spec_json, source, note = result.spec.model_dump_json(), result.source, result.llm_error
        try:
            reply = self._stub.StartMission(pb.MissionSpecMsg(json=spec_json), timeout=5)
        except grpc.RpcError:
            return 502, {"ok": False, "error": f"the orchestrator at {self.orch_addr} is not reachable"}
        if not reply.ok:
            return 400, {"ok": False, "error": reply.error}
        return 200, {"ok": True, "tasks": reply.tasks, "source": source, "llm_error": note}

    def fault(self, unit: str) -> tuple[int, dict]:
        try:
            reply = self._stub.InjectFault(pb.FaultRequest(drone_id=unit), timeout=5)
        except grpc.RpcError:
            return 502, {"ok": False, "error": f"the orchestrator at {self.orch_addr} is not reachable"}
        return 200, {"ok": reply.ok}


def config() -> dict:
    return {
        "zones": [{"id": z.id, "kind": z.kind, "x": z.cx, "y": z.cy, "label": z.label} for z in ZONES.values()],
        "units": [d[0] for d in DRONE_DEFS],
    }


class Handler(BaseHTTPRequestHandler):
    bridge: Bridge  # set by make_server

    def log_message(self, fmt, *args):
        pass  # quiet; the orchestrator's log is the record

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: dict, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/state":
            self._json(self.bridge.snapshot())
        elif self.path == "/config":
            self._json(config())
        else:
            self._json({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        # Requiring a JSON content type makes a browser send a CORS preflight for any
        # cross-origin request, which this server never approves: another site open in
        # the same browser cannot start missions here with a plain form post.
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            self._json({"ok": False, "error": "Content-Type must be application/json"}, 415)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            self._json({"ok": False, "error": "request body missing or too large"}, 413)
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            self._json({"ok": False, "error": "request body is not a JSON object"}, 400)
            return
        if self.path == "/start":
            code, reply = self.bridge.start_mission(str(body.get("nl") or ""))
        elif self.path == "/fault":
            code, reply = self.bridge.fault(str(body.get("drone_id") or ""))
        else:
            code, reply = 404, {"ok": False, "error": "not found"}
        self._json(reply, code)


def make_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                orch_addr: str = DEFAULT_ORCH) -> tuple[ThreadingHTTPServer, Bridge]:
    """Build (not start) the HTTP server and its bridge. Port 0 picks a free port."""
    bridge = Bridge(orch_addr)
    handler = type("BoundHandler", (Handler,), {"bridge": bridge})
    return ThreadingHTTPServer((host, port), handler), bridge


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="STARLING dashboard (HTTP bridge to the gRPC orchestrator).")
    ap.add_argument("--host", default=DEFAULT_HOST,
                    help="interface to bind (default 127.0.0.1; there is no authentication, keep it local)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--orch", default=DEFAULT_ORCH, help="orchestrator address")
    args = ap.parse_args(argv)
    server, bridge = make_server(args.host, args.port, args.orch)
    bridge.start()
    print(f"STARLING dashboard: http://{args.host}:{server.server_port}  (orchestrator at {args.orch}; "
          "unauthenticated, local use only)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        bridge.stop()


if __name__ == "__main__":
    main()
