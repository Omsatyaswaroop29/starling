import pytest


@pytest.fixture(autouse=True)
def _isolated_llm_log(tmp_path, monkeypatch):
    """Tests never write to the real call log, and never see price overrides from the shell."""
    monkeypatch.setenv("STARLING_LLM_LOG", str(tmp_path / "llm_calls.jsonl"))
    monkeypatch.delenv("STARLING_PRICE_IN", raising=False)
    monkeypatch.delenv("STARLING_PRICE_OUT", raising=False)
    return tmp_path / "llm_calls.jsonl"
