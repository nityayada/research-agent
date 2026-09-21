"""Unit tests for configuration."""

from research_agent.config.settings import Settings


def test_settings_defaults():
    s = Settings()
    assert s.LLM_MODEL == "llama-3.3-70b-versatile"
    assert s.EMBED_MODEL == "all-MiniLM-L6-v2"
    assert s.FINAL_PAPER_COUNT == 15
    assert s.BM25_WEIGHT == 0.4
    assert s.SEMANTIC_WEIGHT == 0.6
    assert s.DATABASE_URL.startswith("sqlite")
    assert s.LOG_LEVEL == "INFO"


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    s = Settings()
    assert s.LLM_MODEL == "test-model"
