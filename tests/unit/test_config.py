"""Unit tests for configuration."""

from research_agent.config.settings import Settings


def test_settings_defaults():
    # _env_file=None keeps the test hermetic w.r.t. a developer's .env.
    s = Settings(_env_file=None)
    assert s.LLM_MODEL == "openai/gpt-oss-120b"
    assert s.LLM_REASONING_EFFORT == "low"
    assert s.EMBED_MODEL == "all-MiniLM-L6-v2"
    assert s.FINAL_PAPER_COUNT == 5
    assert s.PARSE_POOL_COUNT == 6
    assert s.BM25_WEIGHT == 0.4
    assert s.SEMANTIC_WEIGHT == 0.6
    assert s.DATABASE_URL.startswith("sqlite")
    assert s.PARSED_CACHE_DIR.name == "parsed"
    assert s.LOG_LEVEL == "INFO"


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    s = Settings(_env_file=None)
    assert s.LLM_MODEL == "test-model"
