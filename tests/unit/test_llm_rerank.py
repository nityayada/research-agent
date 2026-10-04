"""Unit tests for LLM rerank (mocked)."""

from unittest.mock import AsyncMock, patch

import pytest

from research_agent.models.schemas import PaperMetadata, PaperRole
from research_agent.ranking.llm_rerank import llm_rerank


@pytest.fixture(autouse=True)
def _tmp_db(tmp_path, monkeypatch):
    """Rerank caches its classification in the DB: isolate it from repo data."""
    from research_agent.config.settings import settings
    from research_agent.storage import db as store

    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    store.init_db()


def _papers():
    return [
        PaperMetadata(paper_id="1", title="RAG paper", abstract="test"),
        PaperMetadata(paper_id="2", title="Other paper", abstract="test"),
    ]


@pytest.mark.asyncio
async def test_llm_rerank_basic():
    papers = _papers()

    mock_result = [
        {"paper_id": "1", "relevance": 0.95, "role": "core_method", "reason": "Introduces RAG"},
        {"paper_id": "2", "relevance": 0.3, "role": "application", "reason": "Minor relevance"},
    ]

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(
        return_value=(mock_result, {"provider": "groq", "model": "m", "attempts": 1})
    )

    with patch("research_agent.ranking.llm_rerank.get_router", return_value=mock_router):
        result = await llm_rerank(papers, topic="RAG", top_k=2)

    assert len(result) == 2
    assert result[0].paper_id == "1"
    assert result[0].llm_relevance == 0.95
    assert result[0].llm_role == PaperRole.CORE_METHOD


@pytest.mark.asyncio
async def test_llm_rerank_normalizes_a_string_relevance_verdict():
    """A relevance value the provider returned as a string must still score.

    The schema asks for a number and gpt-oss-120b answered with "0.72" on a real
    run. It has to be read as 0.72, because a string in llm_relevance used to
    raise inside apply_relevance_floor and void the whole run.
    """
    papers = _papers()
    mock_result = [
        {"paper_id": "1", "relevance": "0.72", "role": "core_method", "reason": "RAG"},
        {"paper_id": "2", "relevance": 0.3, "role": "application", "reason": "Minor"},
    ]
    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(
        return_value=(mock_result, {"provider": "groq", "model": "m", "attempts": 1})
    )

    with patch("research_agent.ranking.llm_rerank.get_router", return_value=mock_router):
        result = await llm_rerank(papers, topic="RAG", top_k=2)

    by_id = {p.paper_id: p for p in result}
    assert by_id["1"].llm_relevance == pytest.approx(0.72)
    assert isinstance(by_id["1"].llm_relevance, float)


@pytest.mark.asyncio
async def test_llm_rerank_unjudges_an_unusable_relevance_value():
    """A malformed verdict becomes None ("no judgement"), never 0.0.

    0.0 is a real judgement that participates in the relevance floor, so
    laundering a bad value into it would let a parsing error filter real papers
    out of the run.
    """
    papers = _papers()
    mock_result = [
        {"paper_id": "1", "relevance": "excellent", "role": "core_method", "reason": "RAG"},
        {"paper_id": "2", "relevance": 0.3, "role": "application", "reason": "Minor"},
    ]
    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(
        return_value=(mock_result, {"provider": "groq", "model": "m", "attempts": 1})
    )

    with patch("research_agent.ranking.llm_rerank.get_router", return_value=mock_router):
        result = await llm_rerank(papers, topic="RAG", top_k=2)

    by_id = {p.paper_id: p for p in result}
    assert by_id["1"].llm_relevance is None
    assert by_id["2"].llm_relevance == pytest.approx(0.3)
    # still ordered by the one usable score rather than crashing
    assert result[0].paper_id == "2"


@pytest.mark.asyncio
async def test_llm_rerank_reuses_stored_classification():
    """A repeated topic+paper-set reuses the stored classification and makes
    no second LLM call."""
    papers = _papers()
    mock_result = [
        {"paper_id": "1", "relevance": 0.9, "role": "foundational", "reason": "RAG"},
        {"paper_id": "2", "relevance": 0.2, "role": "application", "reason": "Minor"},
    ]
    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(
        return_value=(mock_result, {"provider": "groq", "model": "m", "attempts": 1})
    )

    with patch("research_agent.ranking.llm_rerank.get_router", return_value=mock_router):
        first = await llm_rerank(papers, topic="RAG", top_k=2)
        assert mock_router.complete_json.await_count == 1
        # Second run: cached classification -> no LLM call.
        mock2 = AsyncMock()
        mock2.complete_json = AsyncMock()
        with patch("research_agent.ranking.llm_rerank.get_router", return_value=mock2):
            second = await llm_rerank(_papers(), topic="RAG", top_k=2)
        mock2.complete_json.assert_not_called()

    assert [p.paper_id for p in first] == ["1", "2"]
    assert second[0].paper_id == "1" and second[0].llm_relevance == 0.9
    assert second[0].llm_reason == "RAG"


@pytest.mark.asyncio
async def test_llm_rerank_fallback_on_error():
    papers = _papers()

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(side_effect=Exception("LLM failed"))

    with patch("research_agent.ranking.llm_rerank.get_router", return_value=mock_router):
        result = await llm_rerank(papers, topic="RAG", top_k=2)

    assert len(result) == 2


@pytest.mark.asyncio
async def test_llm_rerank_empty():
    result = await llm_rerank([], topic="RAG")
    assert result == []
