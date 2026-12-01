import pytest


@pytest.fixture(autouse=True)
def _isolated_llm_log(tmp_path, monkeypatch):
    """Tests never write to the real call log and never see provider settings from the shell."""
    monkeypatch.setenv("STARLING_LLM_LOG", str(tmp_path / "llm_calls.jsonl"))
    for var in ("STARLING_PRICE_IN", "STARLING_PRICE_OUT", "STARLING_PROVIDER", "STARLING_MODEL",
                "STARLING_BASE_URL", "STARLING_REASONING_EFFORT",
                "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)  # a key in the developer's shell must never reach a real API
    return tmp_path / "llm_calls.jsonl"
