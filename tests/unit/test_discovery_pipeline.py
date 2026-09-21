"""Unit tests for discovery pipeline."""

from unittest.mock import AsyncMock, patch

import pytest

from research_agent.discovery.pipeline import DiscoverResult, discover_candidates
from research_agent.models.schemas import PaperMetadata


@pytest.mark.asyncio
async def test_discover_candidates():
    mock_papers = [
        PaperMetadata(
            paper_id="1",
            title="Paper One",
            authors=["Author A"],
            abstract="Abstract one.",
        ),
        PaperMetadata(
            paper_id="2",
            title="Paper Two",
            authors=["Author B"],
            abstract="Abstract two.",
        ),
    ]

    with (
        patch(
            "research_agent.discovery.pipeline.expand_queries",
            AsyncMock(return_value=["RAG", "retrieval"]),
        ),
        patch(
            "research_agent.discovery.pipeline.search_many",
            AsyncMock(
                return_value={
                    "papers": mock_papers * 2,
                    "raw_count": 4,
                    "errors": [],
                    "per_query": {},
                }
            ),
        ),
        patch(
            "research_agent.discovery.pipeline.deduplicate",
            return_value=(mock_papers, 0),
        ),
    ):
        result = await discover_candidates("RAG")

    assert result.topic == "RAG"
    assert len(result.expanded_queries) == 2
    assert result.raw_count == 4
    assert result.removed_count == 0
    assert len(result.papers) == 2


def test_discover_result_to_dict():
    result = DiscoverResult(
        topic="RAG",
        expanded_queries=["query1"],
        papers=[],
        raw_count=10,
        removed_count=3,
        errors=[],
    )
    d = result.to_dict()
    assert d["topic"] == "RAG"
    assert d["deduplicated_count"] == 7
    assert d["final_count"] == 0
    assert d["errors"] == []
