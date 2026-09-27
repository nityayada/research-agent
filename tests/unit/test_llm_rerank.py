"""Unit tests for LLM rerank (mocked)."""

from unittest.mock import AsyncMock, patch

import pytest

from research_agent.models.schemas import PaperMetadata, PaperRole
from research_agent.ranking.llm_rerank import llm_rerank


@pytest.mark.asyncio
async def test_llm_rerank_basic():
    papers = [
        PaperMetadata(paper_id="1", title="RAG paper", abstract="test"),
        PaperMetadata(paper_id="2", title="Other paper", abstract="test"),
    ]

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
async def test_llm_rerank_fallback_on_error():
    papers = [
        PaperMetadata(paper_id="1", title="RAG paper", abstract="test"),
        PaperMetadata(paper_id="2", title="Other paper", abstract="test"),
    ]

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(side_effect=Exception("LLM failed"))

    with patch("research_agent.ranking.llm_rerank.get_router", return_value=mock_router):
        result = await llm_rerank(papers, topic="RAG", top_k=2)

    assert len(result) == 2


@pytest.mark.asyncio
async def test_llm_rerank_empty():
    result = await llm_rerank([], topic="RAG")
    assert result == []
