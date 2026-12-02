"""`python -m cli.live` as a real process tree: one command brings up the orchestrator,
four units and the dashboard, and Ctrl+C takes all of them down."""
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("mission_pb2", reason="run `make proto` to generate the gRPC stubs")

from cli import live  # noqa: E402

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _state(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=5) as r:
        return json.loads(r.read())


def _wait(condition, what, timeout=20.0):
    end = time.monotonic() + timeout
    while True:
        try:
            value = condition()
            if value:
                return value
        except OSError:
            pass
        assert time.monotonic() < end, f"timed out waiting for {what}"
        time.sleep(0.2)


def _airborne(http_port):
    return sorted(d["id"] for d in _state(http_port)["drones"] if d["state"] in ("enroute", "working"))


def test_one_command_starts_everything_and_ctrl_c_stops_everything():
    grpc_port, http_port = _free_port(), _free_port()
    proc = subprocess.Popen([sys.executable, "-m", "cli.live", "--grpc-port", str(grpc_port), "--port", str(http_port)],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        _wait(lambda: _state(http_port)["connected"], "the dashboard to reach the orchestrator")
        request = urllib.request.Request(f"http://127.0.0.1:{http_port}/start", data=b'{"nl": ""}',
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=5) as r:
            assert json.loads(r.read())["tasks"] == 6
        # the units are real processes: they take off and report positions that change
        # units pick up their orders on their next heartbeat, so they take off a moment apart
        moving = _wait(lambda: up if len(up := _airborne(http_port)) == 3 else None, "three units to take off")
        assert "DELTA" not in moving, "three active units; the fourth is held in reserve"
    finally:
        proc.send_signal(signal.SIGINT)
        output, _ = proc.communicate(timeout=20)
    assert proc.returncode == 0, output
    assert "STARLING is running" in output and "unit process ids:" in output and "ALPHA" in output
    _wait(lambda: not live.port_open(grpc_port) and not live.port_open(http_port), "both ports to close")


@pytest.mark.xfail(strict=True, reason="a background launcher ignores Ctrl+C; kill orphans the units")
@pytest.mark.parametrize("stop", [signal.SIGINT, signal.SIGTERM], ids=["ctrl-c", "kill"])
def test_a_launcher_started_in_the_background_still_stops_everything(stop):
    # A shell starts a background job (`make live &`, a script, a remote command) with Ctrl+C
    # ignored, and `kill <pid>` sends SIGTERM. Either way the units must not outlive the launcher.
    grpc_port, http_port = _free_port(), _free_port()
    proc = subprocess.Popen([sys.executable, "-m", "cli.live", "--grpc-port", str(grpc_port), "--port", str(http_port)],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True,  # its own process group, so a failed test can clean up
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN))
    try:
        _wait(lambda: _state(http_port)["connected"], "the dashboard to reach the orchestrator")
        proc.send_signal(stop)
        output, _ = proc.communicate(timeout=20)
        assert proc.returncode == 0 and "stopping" in output, output
        _wait(lambda: not live.port_open(grpc_port) and not live.port_open(http_port), "both ports to close")
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def test_refuses_to_start_on_top_of_a_running_system(capsys):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        assert live.main(["--grpc-port", str(busy.getsockname()[1]), "--port", str(_free_port())]) == 2
    assert "already in use" in capsys.readouterr().err
