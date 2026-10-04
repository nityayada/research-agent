"""Unit tests for the DB-backed LLM result cache (extraction + key factors)."""

import pytest

from research_agent.extraction.analysis_cache import (
    analysis_cache_key,
    load_cached_insight,
    store_cached_insight,
)
from research_agent.models.schemas import PaperAnalysisStatus, PaperInsight
from research_agent.storage import db as store


@pytest.fixture(autouse=True)
def _tmp_db(tmp_path, monkeypatch):
    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    store.init_db()


def _insight(paper_id="1706.03762", model="gpt-oss-120b", provider="groq") -> PaperInsight:
    return PaperInsight(
        paper_id=paper_id,
        title="Attention Is All You Need",
        year=2017,
        problem="p",
        research_question="q",
        key_idea="i",
        method="m",
        architecture="a",
        model=model,
        provider=provider,
    )


def test_result_cache_key_is_deterministic():
    base = {
        "paper_id": "1706.03762",
        "content_hash": "abc123",
        "model": "gpt-oss-120b",
        "provider": "groq",
        "prompt_version": "1",
        "schema_version": "1",
    }
    key_a = store.result_cache_key("extract", **base)
    key_b = store.result_cache_key("extract", **base)
    assert key_a == key_b


def test_result_cache_key_sensitive_to_every_factor():
    base = {
        "paper_id": "1706.03762",
        "content_hash": "abc123",
        "model": "gpt-oss-120b",
        "provider": "groq",
        "prompt_version": "1",
        "schema_version": "1",
    }
    reference = store.result_cache_key("extract", **base)
    for field, value in [
        ("paper_id", "1234.56789"),
        ("content_hash", "different"),
        ("model", "gpt-oss-20b"),
        ("provider", "openrouter"),
        ("prompt_version", "2"),
        ("schema_version", "2"),
    ]:
        altered = dict(base)
        altered[field] = value
        assert store.result_cache_key("extract", **altered) != reference, field


def test_analysis_cache_roundtrip():
    insight = _insight()
    key = analysis_cache_key("1706.03762", "abc123", model="gpt-oss-120b", provider="groq")
    assert load_cached_insight(key) is None
    store_cached_insight(key, insight)
    got = load_cached_insight(key)
    assert got is not None
    assert got.paper_id == "1706.03762"
    assert got.title == "Attention Is All You Need"
    assert got.provider == "groq" and got.model == "gpt-oss-120b"
    assert got.status == PaperAnalysisStatus.ANALYSIS_COMPLETE


def test_analysis_cache_keyed_on_model_and_content_hash():
    insight = _insight(model="gpt-oss-120b", provider="groq")
    key_a = analysis_cache_key("1706.03762", "hash1", model="gpt-oss-120b", provider="groq")
    store_cached_insight(key_a, insight)
    # Same paper but a different model / content hash must NOT be served.
    assert load_cached_insight(
        analysis_cache_key("1706.03762", "hash1", model="gpt-oss-20b", provider="groq")
    ) is None
    assert load_cached_insight(
        analysis_cache_key("1706.03762", "hash2", model="gpt-oss-120b", provider="groq")
    ) is None
    assert load_cached_insight(key_a) is not None


def test_scope_and_deep_pass_change_the_key():
    key_full = analysis_cache_key(
        "1", "h", model="m", provider="p", scope="full_text", deep_pass=False
    )
    assert key_full != analysis_cache_key(
        "1", "h", model="m", provider="p", scope="full_text", deep_pass=True
    )
    assert key_full != analysis_cache_key(
        "1", "h", model="m", provider="p", scope="abstract_only", deep_pass=False
    )