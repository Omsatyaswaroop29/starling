"""The mission replay: a recording made by the real planner and simulation, embedded in the dashboard page."""
import json
import re

import pytest

from starling import demo, replay

UNITS = ["ALPHA", "BRAVO", "CHARLIE", "DELTA"]


@pytest.fixture(scope="module")
def rec():
    return replay.record()


def _unit(rec, frame, unit):
    return rec["frames"][frame]["u"][UNITS.index(unit)]


def _frame_at(rec, seconds):
    return round(seconds / rec["tick_seconds"])


def test_one_frame_per_simulation_step_from_plan_to_end(rec):
    assert [u["id"] for u in rec["units"]] == UNITS
    assert len(rec["frames"]) == round(rec["result"]["seconds"] / rec["tick_seconds"]) + 1
    first = rec["frames"][0]
    assert [u[2] for u in first["u"]] == ["idle", "idle", "idle", "standby"], "frame 0 is the plan, before any step"
    assert all(k[0] == "queued" and k[1] == 0 for k in first["k"])
    assert rec["result"] == {"phase": "escalated", "done": 5, "tasks": 6, "seconds": 102.8}


def test_units_actually_travel(rec):
    start, later = _unit(rec, 0, "ALPHA"), _unit(rec, _frame_at(rec, 10), "ALPHA")
    assert (start[0], start[1]) != (later[0], later[1])
    steps = [abs(_unit(rec, i + 1, "ALPHA")[1] - _unit(rec, i, "ALPHA")[1]) for i in range(20)]
    assert max(steps) <= 6.0 + 1e-6, "never faster than the simulation's speed, so playback can interpolate honestly"


def test_recording_shows_the_loss_the_reserve_and_the_escalation(rec):
    assert _unit(rec, _frame_at(rec, 5.6), "BRAVO")[2] != "down"
    assert _unit(rec, _frame_at(rec, 6.0), "BRAVO")[2] == "down"
    assert _unit(rec, _frame_at(rec, 5.6), "DELTA")[2] == "standby"
    assert _unit(rec, _frame_at(rec, 6.4), "DELTA")[2] == "enroute", "the reserve is drawn in and takes off"
    thermal = next(i for i, t in enumerate(rec["tasks"]) if t["type"] == "thermal")
    assert rec["frames"][_frame_at(rec, 39.6)]["k"][thermal][0] != "escalated"
    assert rec["frames"][_frame_at(rec, 40.0)]["k"][thermal][0] == "escalated"
    kinds = [(e["t"], e["kind"]) for e in rec["events"]]
    assert (6.0, "lost") in kinds and (40.0, "lost") in kinds and (40.0, "escalated") in kinds
    assert kinds[0] == (0.0, "start") and kinds[-1] == (102.8, "end")
    assert next(e["text"] for e in rec["events"] if e["kind"] == "escalated") == \
        "T5: no thermal-capable unit available"


def test_recording_is_deterministic_and_agrees_with_the_demo(rec):
    assert replay.record() == rec
    lines = []
    summary = demo.run(out=lines.append)
    assert (summary["phase"], summary["done"], round(summary["seconds"], 1)) == ("escalated", 5, 102.8)
    done_in_demo = [line.split("DONE ")[1] for line in lines if "DONE " in line]
    done_in_recording = [e["text"].removeprefix("DONE ") for e in rec["events"] if e["kind"] == "done"]
    assert done_in_recording == done_in_demo, "the replay tells the same story the demo prints"


def test_clean_run_and_custom_losses():
    clean = replay.record(losses=[])
    assert clean["result"]["phase"] == "complete" and not any(e["kind"] == "lost" for e in clean["events"])
    assert all(u[2] != "down" for f in clean["frames"] for u in f["u"])
    one = replay.record(losses=["CHARLIE@20"])
    lost = [e["text"] for e in one["events"] if e["kind"] == "lost"]
    assert lost == ["LOST CHARLIE: re-auction over 3 surviving units"]


def test_refused_command_has_nothing_to_replay(tmp_path, capsys):
    assert replay.record("order twelve pizzas") == {
        "refused": "no recognisable task in the command (expected a sweep, thermal or map request)",
        "command": "order twelve pizzas"}
    assert replay.main(["--nl", "order twelve pizzas", "-o", str(tmp_path / "r.html")]) == 2
    assert not (tmp_path / "r.html").exists() and "refused" in capsys.readouterr().err


def test_page_is_self_contained_and_carries_the_recording(rec):
    page = replay.build_html(rec)
    assert replay.MARKER not in page and page.count("window.STARLING_REPLAY = ") == 1
    embedded = json.loads(re.search(r"window\.STARLING_REPLAY = (\{.*?\});</script>", page, re.S).group(1))
    assert embedded == rec
    assert not re.search(r'(?:src|href)\s*=\s*["\']', page), "no script, stylesheet, image or link is loaded"
    assert "http://" not in page.replace("http://www.w3.org/2000/svg", "") and "https://" not in page
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert sink not in page


def test_a_command_cannot_break_out_of_the_embedded_data():
    hostile = 'sweep the blocks </script><script>alert(1)</script>'
    page = replay.build_html(replay.record(hostile))
    assert page.count("</script>") == 2, "only the data block and the page's own script are closed"
    assert "<script>alert(1)" not in page
    data_block = re.search(r"window\.STARLING_REPLAY = (\{.*?\});</script>", page, re.S).group(1)
    assert "<" not in data_block, "no markup-significant character survives inside the data"
    embedded = json.loads(re.search(r"window\.STARLING_REPLAY = (\{.*?\});</script>", page, re.S).group(1))
    assert embedded["command"] == hostile, "and the command still round-trips exactly"


def test_command_line_writes_the_page(tmp_path, capsys):
    out = tmp_path / "sub" / "replay.html"
    assert replay.main(["-o", str(out), "--no-faults"]) == 0
    assert out.read_text().startswith("<!doctype html>")
    assert "6 of 6 tasks done" in capsys.readouterr().out


def test_template_without_the_marker_is_an_error_not_a_silent_blank(tmp_path, rec):
    page = tmp_path / "index.html"
    page.write_text("<html></html>")
    with pytest.raises(ValueError, match="marker"):
        replay.build_html(rec, page)
