"""Unit tests for arXiv client (arxiv 4.x API: Client + top-level enums)."""

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest

from research_agent.discovery.arxiv_client import (
    _pdf_url,
    _result_to_paper,
    _short_id,
    search_arxiv,
    search_many,
)
from research_agent.models.schemas import PaperMetadata


def _make_link(href="https://arxiv.org/pdf/2401.12345.pdf", title="pdf"):
    link = MagicMock()
    link.href = href
    link.title = title
    link.content_type = "application/pdf"
    return link


def _make_result(
    title="Test Paper",
    paper_id="2401.12345",
    abstract="Test abstract.",
    authors=None,
    published="2024-01-01",
    with_pdf_link=True,
):
    result = MagicMock()
    result.title = title
    result.entry_id = f"http://arxiv.org/abs/{paper_id}v1"
    result.get_short_id = MagicMock(return_value=f"{paper_id}v1")
    result.summary = abstract
    result.links = [_make_link()] if with_pdf_link else []
    if published is not None:
        result.published = datetime.strptime(published, "%Y-%m-%d").replace(tzinfo=UTC)
    else:
        result.published = None
    result.updated = result.published
    result.primary_category = "cs.CL"
    result.categories = ["cs.CL", "cs.AI"]
    result.authors = [MagicMock() for _ in (authors or ["Author A"])]
    for mock_author, name in zip(result.authors, authors or ["Author A"]):
        mock_author.name = name
    return result


def _mock_client(results: list):
    client = MagicMock()
    client.results = MagicMock(return_value=iter(results))
    return client


def test_short_id_strips_version():
    assert _short_id(_make_result(paper_id="2401.12345")) == "2401.12345"


def test_pdf_url_from_links():
    result = _make_result()
    assert _pdf_url(result, "2401.12345") == "https://arxiv.org/pdf/2401.12345.pdf"


def test_pdf_url_fallback_without_links():
    result = _make_result(with_pdf_link=False)
    assert _pdf_url(result, "2401.12345") == "https://arxiv.org/pdf/2401.12345.pdf"


def test_result_to_paper():
    paper = _result_to_paper(_make_result())
    assert paper.paper_id == "2401.12345"
    assert paper.title == "Test Paper"
    assert paper.authors == ["Author A"]
    assert paper.abstract == "Test abstract."
    assert paper.published_date == "2024-01-01"
    assert paper.fetched_at is not None
    assert paper.categories == ["cs.CL", "cs.AI"]
    assert paper.arxiv_url == "https://arxiv.org/abs/2401.12345"
    assert paper.pdf_url == "https://arxiv.org/pdf/2401.12345.pdf"


def test_result_to_paper_no_date():
    paper = _result_to_paper(_make_result(published=None))
    assert paper.published_date is None


@pytest.mark.asyncio
async def test_search_arxiv():
    mock_results = [_make_result() for _ in range(3)]
    with patch(
        "research_agent.discovery.arxiv_client.ArxivClient",
        return_value=_mock_client(mock_results),
    ):
        papers = await search_arxiv("RAG", max_results=5)
    assert len(papers) == 3
    assert all(isinstance(p, PaperMetadata) for p in papers)


@pytest.mark.asyncio
async def test_search_arxiv_uses_relevance_sort():
    from arxiv import SortCriterion, SortOrder

    mock_client = _mock_client([])
    with (
        patch(
            "research_agent.discovery.arxiv_client.ArxivClient",
            return_value=mock_client,
        ) as mock_cls,
        patch("research_agent.discovery.arxiv_client.ArxivSearch") as mock_search_cls,
    ):
        await search_arxiv("RAG", max_results=5)
    _, search_kwargs = mock_search_cls.call_args
    assert search_kwargs["sort_by"] == SortCriterion.Relevance
    assert search_kwargs["sort_order"] == SortOrder.Descending
    assert mock_cls.called


@pytest.mark.asyncio
async def test_search_many():
    with patch(
        "research_agent.discovery.arxiv_client.ArxivClient",
        side_effect=lambda *a, **k: _mock_client([_make_result() for _ in range(2)]),
    ):
        result = await search_many(["RAG", "retrieval"], max_results_per_query=5)
    assert result["raw_count"] == 4
    assert isinstance(result["papers"], list)
    assert isinstance(result["errors"], list)
