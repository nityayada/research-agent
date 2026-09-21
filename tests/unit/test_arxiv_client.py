"""Unit tests for arXiv client."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from research_agent.discovery.arxiv_client import _result_to_paper, search_arxiv, search_many
from research_agent.models.schemas import PaperMetadata


def _make_mock_result(
    title="Test Paper",
    paper_id="2401.12345",
    abstract="Test abstract.",
    authors=None,
    published="2024-01-01",
):
    result = MagicMock()
    result.title = title
    result.entry_id = f"http://arxiv.org/abs/{paper_id}"
    result.summary = abstract
    result.pdf_url = f"https://arxiv.org/pdf/{paper_id}.pdf"
    if published is not None:
        result.published = datetime.strptime(published, "%Y-%m-%d").replace(tzinfo=UTC)
    else:
        result.published = None
    result.updated = result.published
    result.primary_category = "cs.CL"
    result.categories = []
    result.authors = [MagicMock(name=a) for a in (authors or ["Author A"])]
    return result


def _make_real_mock_result(
    title="Test Paper",
    paper_id="2401.12345",
    abstract="Test abstract.",
    authors=None,
    published="2024-01-01",
):
    """Use a simpler mock that returns plain strings for name attribute."""
    result = MagicMock()
    result.title = title
    result.entry_id = f"http://arxiv.org/abs/{paper_id}"
    result.summary = abstract
    result.pdf_url = f"https://arxiv.org/pdf/{paper_id}.pdf"
    if published is not None:
        result.published = datetime.strptime(published, "%Y-%m-%d").replace(tzinfo=UTC)
    else:
        result.published = None
    result.updated = result.published
    result.primary_category = "cs.CL"
    result.categories = []
    if authors:
        result.authors = [MagicMock() for _ in authors]
        for i, m in enumerate(result.authors):
            m.name = authors[i]
    else:
        result.authors = [MagicMock()]
        result.authors[0].name = "Author A"
    return result


def test_result_to_paper():
    result = _make_real_mock_result()
    paper = _result_to_paper(result)
    assert paper.paper_id == "2401.12345"
    assert paper.title == "Test Paper"
    assert paper.authors == ["Author A"]
    assert paper.abstract == "Test abstract."
    assert paper.published_date == "2024-01-01"
    assert paper.fetched_at is not None
    assert paper.categories == ["cs.CL"]
    assert paper.arxiv_url == "https://arxiv.org/abs/2401.12345"
    assert paper.pdf_url == "https://arxiv.org/pdf/2401.12345.pdf"


def test_result_to_paper_no_date():
    result = _make_real_mock_result(published=None)
    paper = _result_to_paper(result)
    assert paper.published_date is None


@pytest.mark.asyncio
async def test_search_arxiv():
    mock_results = [_make_real_mock_result() for _ in range(3)]
    mock_search = MagicMock()
    mock_search.results = AsyncMock(return_value=iter(mock_results))
    with patch("research_agent.discovery.arxiv_client.ArxivSearch", return_value=mock_search):
        papers = await search_arxiv("RAG", max_results=5)
    assert len(papers) == 3
    assert all(isinstance(p, PaperMetadata) for p in papers)


@pytest.mark.asyncio
async def test_search_many():
    def make_results():
        return [_make_real_mock_result() for _ in range(2)]

    mock_search = MagicMock()
    mock_search.results = AsyncMock(side_effect=lambda: iter(make_results()))
    with patch("research_agent.discovery.arxiv_client.ArxivSearch", return_value=mock_search):
        result = await search_many(["RAG", "retrieval"], max_results_per_query=5)
    assert result["raw_count"] == 4
    assert isinstance(result["papers"], list)
    assert isinstance(result["errors"], list)
