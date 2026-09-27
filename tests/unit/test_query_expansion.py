"""Unit tests for query expansion."""

from unittest.mock import AsyncMock, patch

import pytest

from research_agent.discovery.query_expansion import expand_queries, rule_based_expansion


def test_rule_based_expansion():
    queries = rule_based_expansion("RAG", n=4)
    assert len(queries) == 4
    assert queries[0] == "RAG"


def test_rule_based_expansion_limits():
    queries = rule_based_expansion("RAG", n=2)
    assert len(queries) == 2
    assert "RAG" in queries[0]


@pytest.mark.asyncio
async def test_expand_queries_with_llm():
    mock_result = {
        "queries": ["retrieval augmented generation", "knowledge intensive NLP"],
        "canonical_titles": ["Attention Is All You Need"],
    }
    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(
        return_value=(mock_result, {"provider": "groq", "model": "m", "attempts": 1})
    )

    with (
        patch(
            "research_agent.discovery.query_expansion.get_router",
            return_value=mock_router,
        ),
        patch(
            "research_agent.discovery.query_expansion.settings.LLM_API_KEY",
            "test-key",
        ),
    ):
        result = await expand_queries("RAG", n=4)
    assert result["queries"] == ["retrieval augmented generation", "knowledge intensive NLP"]
    assert result["canonical_titles"] == ["Attention Is All You Need"]
    assert result["error"] is None


@pytest.mark.asyncio
async def test_expand_queries_fallback_no_key():
    with patch("research_agent.discovery.query_expansion.settings.LLM_API_KEY", ""):
        result = await expand_queries("RAG", n=3)
    assert len(result["queries"]) == 3
    assert result["queries"][0] == "RAG"
    assert result["canonical_titles"] == []
    assert "LLM_API_KEY" in result["error"]


@pytest.mark.asyncio
async def test_expand_queries_fallback_on_error():
    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(side_effect=Exception("LLM failed"))
    with (
        patch(
            "research_agent.discovery.query_expansion.get_router",
            return_value=mock_router,
        ),
        patch(
            "research_agent.discovery.query_expansion.settings.LLM_API_KEY",
            "test-key",
        ),
    ):
        result = await expand_queries("RAG", n=3)
    assert len(result["queries"]) == 3
    assert result["canonical_titles"] == []
    # The reason must travel with the fallback so the pipeline can say why.
    assert "LLM failed" in result["error"]
