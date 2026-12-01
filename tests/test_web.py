"""Dashboard bridge over real HTTP, against a real orchestrator and agents.
Needs the generated stubs (`make proto`)."""
import inspect
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

pb = pytest.importorskip("mission_pb2", reason="run `make proto` to generate the gRPC stubs")

from orchestrator import server as orch  # noqa: E402
from web import server as web  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture
def dash(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    grpc_server, servicer, port = orch.build_server("127.0.0.1", 0, health_watch=False, echo=False)
    for unit in ("ALPHA", "BRAVO", "CHARLIE", "DELTA"):
        servicer.Register(pb.RegisterRequest(drone_id=unit), None)
    http, bridge = web.make_server("127.0.0.1", 0, f"127.0.0.1:{port}")
    bridge.start()
    threading.Thread(target=http.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{http.server_port}"
    yield base, servicer
    http.shutdown()
    bridge.stop()
    servicer.stop()
    grpc_server.stop(0)


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.headers, r.read()


def _post(url, payload, content_type="application/json"):
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _state(base, until, timeout=5.0):
    end = time.monotonic() + timeout
    while True:
        state = json.loads(_get(base + "/state")[2])
        if until(state):
            return state
        assert time.monotonic() < end, f"state never satisfied the condition: {state}"
        time.sleep(0.05)


def test_local_only_by_default():
    assert web.DEFAULT_HOST == "127.0.0.1" and orch.DEFAULT_HOST == "127.0.0.1"
    assert inspect.signature(web.make_server).parameters["host"].default == "127.0.0.1"
    assert inspect.signature(orch.build_server).parameters["host"].default == "127.0.0.1"


def test_page_is_served_and_never_parses_server_data_as_html(dash):
    base, _ = dash
    status, headers, body = _get(base + "/")
    page = body.decode()
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert "STARLING mission control" in page
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert sink not in page, f"{sink} would let log or task text be parsed as markup"


def test_config_lists_zones_and_units(dash):
    base, _ = dash
    cfg = json.loads(_get(base + "/config")[2])
    assert {z["id"] for z in cfg["zones"]} >= {"BLK-1", "COLLAPSE", "CORRIDOR", "STAGING"}
    assert cfg["units"] == ["ALPHA", "BRAVO", "CHARLIE", "DELTA"]


def test_state_reports_connection_then_a_started_mission(dash):
    base, _ = dash
    state = _state(base, lambda s: s["connected"])
    assert state["phase"] == "idle" and state["tasks"] == []

    status, reply = _post(base + "/start", {"nl": "sweep all blocks and map the corridor"})
    assert status == 200 and reply == {"ok": True, "tasks": 5, "source": "rules", "llm_error": None}
    state = _state(base, lambda s: len(s["tasks"]) == 5)
    assert state["phase"] == "running" and {t["type"] for t in state["tasks"]} == {"sweep", "map"}


def test_blank_command_starts_the_default_mission(dash):
    base, _ = dash
    status, reply = _post(base + "/start", {"nl": "   "})
    assert status == 200 and reply["tasks"] == 6 and reply["source"] == "default"


def test_command_that_is_not_a_mission_is_refused_with_the_reason(dash):
    base, servicer = dash
    status, reply = _post(base + "/start", {"nl": "order twelve pizzas"})
    assert status == 400 and reply["ok"] is False and "no recognisable task" in reply["error"]
    assert servicer._tasks == [], "nothing was started"


def test_simulated_loss_moves_work_and_shows_in_the_log(dash):
    base, _ = dash
    _post(base + "/start", {"nl": ""})
    status, reply = _post(base + "/fault", {"drone_id": "BRAVO"})
    assert status == 200 and reply == {"ok": True}
    state = _state(base, lambda s: any("LOST BRAVO" in line for line in s["log"]))
    assert next(d for d in state["drones"] if d["id"] == "BRAVO")["state"] == "down"
    assert any("reserve->DELTA" in line for line in state["log"])
    assert _post(base + "/fault", {"drone_id": "NOBODY"}) == (200, {"ok": False})


def test_escalation_reaches_the_page_state(dash):
    base, _ = dash
    _post(base + "/start", {"nl": ""})
    _post(base + "/fault", {"drone_id": "BRAVO"})
    _post(base + "/fault", {"drone_id": "DELTA"})
    state = _state(base, lambda s: s["escalations"])
    assert state["escalations"] == ["T5: no thermal-capable unit available"]


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded"])
def test_posts_that_a_cross_site_form_could_send_are_rejected(dash, content_type):
    base, servicer = dash
    status, reply = _post(base + "/start", b'{"nl": ""}', content_type=content_type)
    assert status == 415 and reply["ok"] is False
    assert servicer._tasks == []


def test_malformed_and_oversized_bodies_are_rejected(dash):
    base, _ = dash
    assert _post(base + "/start", b"{not json")[0] == 400
    assert _post(base + "/start", b"[1, 2]")[0] == 400
    assert _post(base + "/start", {"nl": "x" * (web.MAX_BODY + 1)})[0] == 413
    assert _post(base + "/nowhere", {})[0] == 404


def test_unreachable_orchestrator_is_reported_not_hidden():
    http, bridge = web.make_server("127.0.0.1", 0, "127.0.0.1:1")  # nothing listens on port 1
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{http.server_port}"
        state = json.loads(_get(base + "/state")[2])
        assert state["connected"] is False and state["orchestrator"] == "127.0.0.1:1"
        status, reply = _post(base + "/start", {"nl": ""})
        assert status == 502 and "not reachable" in reply["error"]
    finally:
        http.shutdown()
        bridge.stop()
