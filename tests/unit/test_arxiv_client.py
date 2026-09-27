"""Unit tests for arXiv discovery (curl transport + stdlib Atom parsing)."""

from unittest.mock import patch
from urllib.parse import quote_plus

import pytest

from research_agent.discovery.arxiv_client import (
    FeedFetchError,
    _build_query_url,
    _entry_to_paper,
    _parse_feed,
    search_arxiv,
    search_many,
)
from research_agent.models.schemas import PaperMetadata

SAMPLE_FEED = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.12345v1</id>
    <updated>2024-01-15T00:00:00Z</updated>
    <published>2024-01-14T00:00:00Z</published>
    <title>Test  Paper
      Title</title>
    <summary>Test abstract here.</summary>
    <author><name>Author A</name></author>
    <author><name>Author B</name></author>
    <arxiv:primary_category term="cs.CL"/>
    <category term="cs.CL"/>
    <category term="cs.AI"/>
    <link href="http://arxiv.org/abs/2401.12345v1" rel="alternate" type="text/html"/>
    <link title="pdf" href="https://arxiv.org/pdf/2401.12345v1" rel="related" type="application/pdf"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2401.99999v2</id>
    <updated>2024-02-01T00:00:00Z</updated>
    <published>2024-01-30T00:00:00Z</published>
    <title>Second Paper</title>
    <summary>Another abstract.</summary>
    <author><name>Solo Author</name></author>
    <category term="cs.CV"/>
    <link href="http://arxiv.org/abs/2401.99999v2" rel="alternate" type="text/html"/>
  </entry>
</feed>
"""


def test_build_query_url():
    url = _build_query_url("RAG", 25)
    assert url.startswith("https://export.arxiv.org/api/query?")
    expected = quote_plus('all:"RAG"')
    assert f"search_query={expected}" in url
    assert "max_results=25" in url
    assert "sortBy=relevance" in url
    assert "start=0" in url


def test_build_query_url_start_offset():
    url = _build_query_url("RAG", 25, start=25)
    assert "start=25" in url


def test_build_query_url_with_categories():
    url = _build_query_url("RAG", 25, categories=["cs.CL", "cs.LG"])
    expected = quote_plus('all:"RAG" AND (cat:cs.CL OR cat:cs.LG)')
    assert f"search_query={expected}" in url


def test_build_query_url_field_prefixed_verbatim():
    url = _build_query_url('ti:"Attention Is All You Need"', 10)
    expected = quote_plus('ti:"Attention Is All You Need"')
    assert f"search_query={expected}" in url


def test_build_query_url_field_prefixed_with_categories():
    url = _build_query_url(
        'ti:"Attention Is All You Need"', 10, categories=["cs.CL", "cs.LG"]
    )
    expected = quote_plus('ti:"Attention Is All You Need" AND (cat:cs.CL OR cat:cs.LG)')
    assert f"search_query={expected}" in url


def test_parse_feed():
    entries = _parse_feed(SAMPLE_FEED)
    assert len(entries) == 2
    first = entries[0]
    assert first["paper_id"] == "2401.12345"
    assert first["title"] == "Test Paper Title"
    assert first["authors"] == ["Author A", "Author B"]
    assert first["published_date"] == "2024-01-14"
    assert first["categories"] == ["cs.CL", "cs.AI"]
    assert first["pdf_url"] == "https://arxiv.org/pdf/2401.12345v1"
    assert first["arxiv_url"] == "https://arxiv.org/abs/2401.12345"


def test_parse_feed_pdf_fallback():
    entries = _parse_feed(SAMPLE_FEED)
    second = entries[1]
    assert second["paper_id"] == "2401.99999"
    assert second["pdf_url"] == "https://arxiv.org/pdf/2401.99999.pdf"


def test_parse_feed_empty():
    feed = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom"></feed>"""
    assert _parse_feed(feed) == []


def test_entry_to_paper():
    paper = _entry_to_paper(_parse_feed(SAMPLE_FEED)[0])
    assert isinstance(paper, PaperMetadata)
    assert paper.paper_id == "2401.12345"
    assert paper.fetched_at is not None


@pytest.mark.asyncio
async def test_search_arxiv():
    with patch(
        "research_agent.discovery.arxiv_client._fetch_feed_xml",
        return_value=SAMPLE_FEED,
    ):
        papers = await search_arxiv("RAG", max_results=5)
    assert len(papers) == 2
    assert all(isinstance(p, PaperMetadata) for p in papers)


@pytest.mark.asyncio
async def test_search_many_paces_between_queries():
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    with (
        patch(
            "research_agent.discovery.arxiv_client._fetch_feed_xml",
            return_value=SAMPLE_FEED,
        ),
        patch("asyncio.sleep", side_effect=fake_sleep),
    ):
        result = await search_many(["RAG", "retrieval", "RAG survey"], max_results_per_query=5)
    assert result["raw_count"] == 6
    assert result["errors"] == []
    assert len(sleeps) == 2
    assert all(s > 0 for s in sleeps)


@pytest.mark.asyncio
async def test_no_response_http_zero_retries_then_succeeds():
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    with (
        patch(
            "research_agent.discovery.arxiv_client._fetch_feed_xml",
            side_effect=[
                FeedFetchError("http://x", 0),
                SAMPLE_FEED,
            ],
        ),
        patch("asyncio.sleep", side_effect=fake_sleep),
    ):
        papers = await search_arxiv("RAG", max_results=5)
    assert len(papers) == 2
    assert sleeps == [30.0]


@pytest.mark.asyncio
async def test_rate_limited_request_backs_off_then_succeeds():
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    with (
        patch(
            "research_agent.discovery.arxiv_client._fetch_feed_xml",
            side_effect=[
                FeedFetchError("http://x", 406),
                SAMPLE_FEED,
            ],
        ),
        patch("asyncio.sleep", side_effect=fake_sleep),
    ):
        papers = await search_arxiv("RAG", max_results=5)
    assert len(papers) == 2
    assert sleeps == [30.0]


@pytest.mark.asyncio
async def test_rate_limit_uses_exponential_backoff():
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    with (
        patch(
            "research_agent.discovery.arxiv_client._fetch_feed_xml",
            side_effect=FeedFetchError("http://x", 429),
        ),
        patch("asyncio.sleep", side_effect=fake_sleep),
        pytest.raises(FeedFetchError),
    ):
        await search_arxiv("RAG", max_results=5)
    assert sleeps == [30.0, 60.0]


@pytest.mark.asyncio
async def test_non_rate_limit_http_error_fails_fast():
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    with (
        patch(
            "research_agent.discovery.arxiv_client._fetch_feed_xml",
            side_effect=FeedFetchError("http://x", 400),
        ),
        patch("asyncio.sleep", side_effect=fake_sleep),
        pytest.raises(FeedFetchError),
    ):
        await search_arxiv("RAG", max_results=5)
    assert sleeps == []


@pytest.mark.asyncio
async def test_missing_curl_raises_clear_error():
    with (
        patch("research_agent.discovery.arxiv_client._find_curl", return_value=None),
        pytest.raises(RuntimeError, match="curl is required"),
    ):
        await search_arxiv("RAG", max_results=5)


def test_find_curl_skips_broken_binaries():
    from unittest.mock import MagicMock

    from research_agent.discovery.arxiv_client import _find_curl

    good = MagicMock()
    good.returncode = 0
    with (
        patch("shutil.which", return_value="/bad/curl"),
        patch("subprocess.run", side_effect=[OSError("bad cpu"), OSError("bad cpu"), good]),
    ):
        # System candidates fail; the PATH curl is used.
        assert _find_curl() == "/bad/curl"


def test_fetch_error_message_format():
    err = FeedFetchError("http://x", 406)
    assert "HTTP 406" in str(err)
    assert err.status == 406


def test_fetch_sends_descriptive_user_agent():
    from unittest.mock import MagicMock

    from research_agent.discovery import arxiv_client

    proc = MagicMock()
    proc.returncode = 0
    proc.stdout = "<feed/>\n200"
    with (
        patch.object(arxiv_client, "_find_curl", return_value="/usr/bin/curl"),
        patch.object(arxiv_client.subprocess, "run", return_value=proc) as mock_run,
    ):
        arxiv_client._fetch_feed_xml("http://x")
    args = mock_run.call_args[0][0]
    assert "-A" in args
    ua = args[args.index("-A") + 1]
    assert ua.startswith("ResearchAgent/")
