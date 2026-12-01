"""The single-process demo is the README quickstart, so its outcomes are pinned."""
import pytest

from starling import demo


@pytest.fixture(autouse=True)
def _no_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def _run(*args, **kw):
    lines = []
    summary = demo.run(*args, out=lines.append, **kw)
    return summary, "\n".join(lines)


def test_default_scenario_recovers_once_then_escalates_the_work_nobody_can_do():
    summary, text = _run()
    assert summary["phase"] == "escalated" and (summary["done"], summary["tasks"]) == (5, 6)
    assert summary["escalations"] == ["T5 thermal@COLLAPSE: no thermal-capable unit available"]
    assert "T5 thermal@COLLAPSE  ->  DELTA  (reserve activated)" in text
    assert "ESCALATED TO HUMAN: no thermal-capable unit available" in text
    assert text.index("LOST BRAVO") < text.index("LOST DELTA") < text.index("mission ended")


def test_clean_run_completes_everything():
    summary, text = _run(losses=[])
    assert summary["phase"] == "complete" and summary["done"] == summary["tasks"] == 6
    assert "every task completed without human intervention" in text and "LOST" not in text


def test_a_single_loss_is_absorbed_without_a_human():
    summary, _ = _run(losses=["BRAVO@6"])
    assert summary["phase"] == "complete" and summary["escalations"] == []


def test_a_command_that_is_not_a_mission_is_refused_and_nothing_is_planned():
    summary, text = _run("order twelve pizzas")
    assert summary["phase"] == "refused"
    assert "REFUSED" in text and "plan  (CBBA" not in text
    assert demo.main(["--nl", "order twelve pizzas"]) == 2


def test_cli_flags(capsys):
    assert demo.main(["--no-faults"]) == 0
    assert "6/6 tasks done, 0 escalated" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="unknown unit 'ZULU'"):
        demo.main(["--lose", "ZULU@5"])
