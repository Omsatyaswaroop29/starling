"""Browser dashboard for STARLING. Bridges the gRPC StreamState feed (which
browsers can't speak directly) to plain HTTP/JSON, and serves a single-page
live view: fleet map, telemetry, flight-recorder log, and operator controls
(start mission / kill a unit) that call back into the same gRPC service.

Run from the repo root, after the orchestrator and agents are already up:
    python -m web.server
Then open http://localhost:8765
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import grpc

import mission_pb2 as pb
import mission_pb2_grpc as rpc
from starling import intent
from starling.domain import DRONE_DEFS, ZONES

ORCH_ADDR = "localhost:50051"
HTTP_PORT = 8765

_state_lock = threading.Lock()
_latest = {"phase": "idle", "drones": [], "tasks": [], "escalations": [], "elapsed": 0.0, "log": []}


def _stream_loop():
    """Background thread: keep _latest fresh from the orchestrator's StreamState."""
    while True:
        try:
            chan = grpc.insecure_channel(ORCH_ADDR)
            stub = rpc.OrchestratorStub(chan)
            for state in stub.StreamState(pb.StreamRequest(client="web-dashboard")):
                with _state_lock:
                    _latest["phase"] = state.phase
                    _latest["elapsed"] = state.elapsed
                    _latest["drones"] = [
                        {"id": d.id, "state": d.state, "battery": d.battery,
                         "x": d.pos.x, "y": d.pos.y, "current_task": d.current_task}
                        for d in state.drones
                    ]
                    _latest["tasks"] = [
                        {"id": t.id, "type": t.type, "zone": t.zone, "status": t.status,
                         "assigned_to": t.assigned_to, "progress": t.progress}
                        for t in state.tasks
                    ]
                    _latest["escalations"] = list(state.escalations)
                    _latest["log"] = list(state.log)
        except grpc.RpcError:
            time.sleep(1.0)  # orchestrator not up yet / restarted - keep retrying


ZONES_JSON = json.dumps([
    {"id": z.id, "kind": z.kind, "x": z.cx, "y": z.cy, "label": z.label}
    for z in ZONES.values()
])
DRONE_IDS = [d[0] for d in DRONE_DEFS]

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>STARLING · live</title>
<style>
  :root { --bg:#0a0b0d; --panel:#111317; --line:#23262b; --fg:#dfe3e8; --dim:#7b8390;
          --accent:#6fb7ff; --warn:#e8b766; --bad:#e8716f; --ok:#5fd0a0; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
  .wrap { max-width:1180px; margin:24px auto; padding:0 16px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:14px;
          overflow:hidden; }
  .map-card { position:relative; height:560px; }
  svg { width:100%; height:100%; display:block; }
  .zone-label { fill:var(--dim); font-size:11px; font-family:ui-monospace,monospace; }
  .zone-shape { fill:#1a1d22; stroke:#2a2e35; stroke-width:1; }
  .zone-hazard { fill:#241a1a; stroke:#3a2424; }
  .drone-label { fill:var(--fg); font-size:11px; font-weight:600; }
  .drone-sub { fill:var(--dim); font-size:9px; font-family:ui-monospace,monospace; }
  .hud { position:absolute; top:16px; left:16px; right:16px; display:flex;
         justify-content:space-between; align-items:flex-start; pointer-events:none; }
  .brand { font-size:13px; letter-spacing:.12em; color:var(--dim); }
  .brand b { color:var(--fg); letter-spacing:.18em; }
  .live { display:flex; align-items:center; gap:6px; font-size:11px; color:var(--dim);
          font-family:ui-monospace,monospace; }
  .dot { width:7px; height:7px; border-radius:50%; background:var(--ok);
         box-shadow:0 0 8px var(--ok); }
  .panel-row { display:flex; gap:16px; margin-top:16px; }
  .feed, .roster { flex:1; padding:14px 16px; }
  .feed { flex:1.3; height:230px; overflow-y:auto; font-family:ui-monospace,monospace;
          font-size:12px; line-height:1.65; }
  .feed div { color:var(--dim); }
  .feed div b { color:var(--fg); }
  .feed .esc { color:var(--bad); }
  .roster table { width:100%; border-collapse:collapse; font-size:12.5px; }
  .roster th { text-align:left; color:var(--dim); font-weight:500; padding:4px 6px;
               border-bottom:1px solid var(--line); }
  .roster td { padding:6px 6px; border-bottom:1px solid #1b1e23; }
  .bar { display:inline-block; width:60px; height:6px; background:#1f2329;
         border-radius:3px; overflow:hidden; vertical-align:middle; }
  .bar i { display:block; height:100%; background:var(--ok); }
  .pill { font-size:10px; padding:2px 7px; border-radius:20px; text-transform:uppercase;
          letter-spacing:.04em; }
  .pill.idle { background:#23262b; color:var(--dim); }
  .pill.enroute { background:#173049; color:var(--accent); }
  .pill.working { background:#3a3115; color:var(--warn); }
  .pill.standby { background:#142d27; color:var(--ok); }
  .pill.down { background:#3a1818; color:var(--bad); }
  .controls { padding:12px 16px; display:flex; gap:8px; flex-wrap:wrap; align-items:center;
              border-top:1px solid var(--line); }
  button { background:#1a1d22; color:var(--fg); border:1px solid var(--line);
           border-radius:8px; padding:7px 12px; font-size:12px; cursor:pointer; }
  button:hover { border-color:var(--accent); color:var(--accent); }
  button.kill:hover { border-color:var(--bad); color:var(--bad); }
  input[type=text] { background:#1a1d22; border:1px solid var(--line); color:var(--fg);
           border-radius:8px; padding:7px 10px; font-size:12px; flex:1; min-width:240px; }
  .phase-running { color:var(--ok); }
  .phase-escalated { color:var(--bad); }
  .phase-complete { color:var(--accent); }
</style></head>
<body><div class="wrap">

<div class="card map-card">
  <div class="hud">
    <div class="brand"><b>STARLING</b><br>mission control</div>
    <div class="live"><span class="dot"></span><span id="phase">LIVE</span> &nbsp; t+<span id="elapsed">0.0</span>s</div>
  </div>
  <svg id="map" viewBox="0 0 900 650"></svg>
</div>

<div class="card controls">
  <input id="nl" type="text" placeholder="natural-language mission command (blank = default Midtown mission)">
  <button onclick="startMission()">Start mission</button>
  <span style="color:var(--dim);font-size:12px;margin-left:8px;">Kill a unit:</span>
  <span id="killbtns"></span>
</div>

<div class="panel-row">
  <div class="card roster">
    <table>
      <tr><th>UNIT</th><th>STATE</th><th>BATTERY</th><th>TASK</th></tr>
      <tbody id="roster"></tbody>
    </table>
  </div>
  <div class="card feed" id="feed"></div>
</div>

</div>
<script>
const ZONES = __ZONES__;
const DRONE_IDS = __DRONES__;

function svgZones() {
  return ZONES.map(z => {
    const w = z.kind === "block" ? 90 : (z.kind === "hazard" ? 70 : 110);
    const h = z.kind === "block" ? 70 : 60;
    const cls = z.kind === "hazard" ? "zone-shape zone-hazard" : "zone-shape";
    return `<rect class="${cls}" x="${z.x-w/2}" y="${z.y-h/2}" width="${w}" height="${h}" rx="8"/>
            <text class="zone-label" x="${z.x-w/2+6}" y="${z.y-h/2+16}">${z.label}</text>`;
  }).join("");
}

const STATE_COLOR = {idle:"#7b8390", enroute:"#6fb7ff", working:"#e8b766",
                      standby:"#5fd0a0", down:"#e8716f"};

function render(s) {
  document.getElementById("phase").textContent = s.phase.toUpperCase();
  document.getElementById("phase").className = "phase-" + s.phase;
  document.getElementById("elapsed").textContent = s.elapsed.toFixed(1);

  const map = document.getElementById("map");
  let svg = svgZones();
  for (const d of s.drones) {
    const c = STATE_COLOR[d.state] || "#7b8390";
    const pulse = (d.state === "enroute" || d.state === "working")
      ? `<circle cx="${d.x}" cy="${d.y}" r="13" fill="none" stroke="${c}" stroke-width="1.5" opacity="0.5">
           <animate attributeName="r" values="9;18;9" dur="1.6s" repeatCount="indefinite"/>
           <animate attributeName="opacity" values="0.6;0;0.6" dur="1.6s" repeatCount="indefinite"/>
         </circle>` : "";
    svg += `${pulse}
      <circle cx="${d.x}" cy="${d.y}" r="7" fill="${c}"/>
      <text class="drone-label" x="${d.x+11}" y="${d.y-4}">${d.id}</text>
      <text class="drone-sub" x="${d.x+11}" y="${d.y+9}">${d.state}${d.current_task ? " · "+d.current_task : ""}</text>`;
  }
  map.innerHTML = svg;

  const roster = document.getElementById("roster");
  roster.innerHTML = s.drones.map(d => `
    <tr>
      <td>${d.id}</td>
      <td><span class="pill ${d.state}">${d.state}</span></td>
      <td><span class="bar"><i style="width:${d.battery}%; background:${d.battery<25?'#e8716f':d.battery<60?'#e8b766':'#5fd0a0'}"></i></span> ${d.battery.toFixed(0)}%</td>
      <td>${d.current_task || "-"}</td>
    </tr>`).join("");

  const done = s.tasks.filter(t => t.status === "done").length;
  const feed = document.getElementById("feed");
  const lines = s.log.slice(-60).map(l => `<div>${l}</div>`).join("");
  feed.innerHTML = lines + `<div><b>tasks: ${done}/${s.tasks.length} done</b></div>`
    + s.escalations.map(e => `<div class="esc">! ${e}</div>`).join("");
  feed.scrollTop = feed.scrollHeight;

  document.getElementById("killbtns").innerHTML = s.drones
    .filter(d => d.state !== "down")
    .map(d => `<button class="kill" onclick="kill('${d.id}')">${d.id}</button>`).join(" ");
}

async function poll() {
  try {
    const r = await fetch("/state");
    render(await r.json());
  } catch (e) {}
  setTimeout(poll, 300);
}

async function startMission() {
  await fetch("/start", {method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({nl: document.getElementById("nl").value})});
}
async function kill(id) {
  await fetch("/fault", {method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({drone_id: id})});
}

poll();
</script>
</body></html>"""

PAGE = PAGE.replace("__ZONES__", ZONES_JSON).replace("__DRONES__", json.dumps(DRONE_IDS))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # quiet; the gRPC orchestrator log is the source of truth

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/state":
            with _state_lock:
                self._json(_latest)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        chan = grpc.insecure_channel(ORCH_ADDR)
        stub = rpc.OrchestratorStub(chan)
        if self.path == "/start":
            nl = (body.get("nl") or "").strip()
            spec_json, note = "", None   # blank command = the built-in default mission
            if nl:
                try:
                    result = intent.parse(nl)
                except intent.IntentError as e:
                    self._json({"ok": False, "error": str(e)}, code=400)
                    return
                spec_json, note = result.spec.model_dump_json(), result.llm_error
            reply = stub.StartMission(pb.MissionSpecMsg(json=spec_json))
            if not reply.ok:
                self._json({"ok": False, "error": reply.error}, code=400)
                return
            self._json({"ok": True, "tasks": reply.tasks, "llm_error": note})
        elif self.path == "/fault":
            reply = stub.InjectFault(pb.FaultRequest(drone_id=body.get("drone_id", "")))
            self._json({"ok": reply.ok})
        else:
            self.send_response(404)
            self.end_headers()


def main():
    threading.Thread(target=_stream_loop, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", HTTP_PORT), Handler)
    print(f"STARLING dashboard: http://localhost:{HTTP_PORT}  (orchestrator @ {ORCH_ADDR})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
