"""Unit tests for arXiv discovery (curl transport + stdlib Atom parsing)."""

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch
from urllib.parse import quote_plus

import pytest

from research_agent.config.settings import settings
from research_agent.discovery.arxiv_client import (
    FeedFetchError,
    _build_query_url,
    _entry_to_paper,
    _parse_feed,
    _parse_retry_after,
    _strip_response_headers,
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

EMPTY_FEED = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom"></feed>"""


@pytest.fixture(autouse=True)
def _clean_arxiv_cache(tmp_path, monkeypatch):
    """Discovery caches under PARSED_CACHE_DIR — every test gets a throwaway
    dir so the real data/parsed cache is never written from tests, and cached
    results cannot leak between tests."""
    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path)
    return tmp_path / "arxiv"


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


# --------------------------------------------------------------------------
# Rate limiting is a property of the host, not of one query
# --------------------------------------------------------------------------


def test_parse_retry_after_reads_seconds():
    assert _parse_retry_after("HTTP/1.1 429\r\nRetry-After: 42\r\n\r\n") == 42.0


def test_parse_retry_after_ignores_absent_and_malformed():
    assert _parse_retry_after(None) is None
    assert _parse_retry_after("Content-Type: text/html") is None
    # An HTTP-date form is not honoured; arXiv does not send one today.
    assert _parse_retry_after("Retry-After: Wed, 21 Oct 2026 07:28:00 GMT") is None


def test_parse_retry_after_is_bounded():
    """A stray huge value must not park the run for an hour."""
    assert _parse_retry_after("Retry-After: 99999") == 120.0


@pytest.mark.asyncio
async def test_retry_after_overrides_our_backoff_guess():
    """Guessing shorter than the server asked is what keeps an IP throttled, so
    arXiv's own advice has to win over our exponential guess."""
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    with (
        patch(
            "research_agent.discovery.arxiv_client._fetch_feed_xml",
            side_effect=[FeedFetchError("http://x", 429, retry_after=90.0), SAMPLE_FEED],
        ),
        patch("asyncio.sleep", side_effect=fake_sleep),
    ):
        papers = await search_arxiv("RAG", max_results=5)
    assert len(papers) == 2
    assert sleeps == [90.0]


@pytest.mark.asyncio
async def test_fan_out_stops_after_a_refusal_instead_of_burning_every_query():
    """Six queries each running a 30s+60s ladder against a wall is what turned a
    rate limit into a fifteen-minute run that stayed rate-limited throughout."""
    attempts: list[str] = []

    async def fake_sleep(delay: float) -> None:
        return None

    def _refuse(url: str) -> str:
        attempts.append(url)
        raise FeedFetchError(url, 429)

    queries = [f"all:q{i}" for i in range(6)]
    with (
        patch(
            "research_agent.discovery.arxiv_client._fetch_feed_xml", side_effect=_refuse
        ),
        patch("asyncio.sleep", side_effect=fake_sleep),
    ):
        result = await search_many(queries, max_results_per_query=5)

    assert result["rate_limited"] is True
    # Three attempts for the first query (its ladder), and none for the rest.
    assert len(attempts) == 3
    assert len(result["errors"]) == 6
    assert "skipped" in result["errors"][1]


@pytest.mark.asyncio
async def test_fan_out_keeps_the_queries_that_succeeded_before_the_refusal():
    with (
        patch(
            "research_agent.discovery.arxiv_client._fetch_feed_xml",
            # The second query has to exhaust its whole ladder before the refusal
            # counts as the host throttling us, not just one request.
            side_effect=[
                SAMPLE_FEED,
                FeedFetchError("http://x", 429),
                FeedFetchError("http://x", 429),
                FeedFetchError("http://x", 429),
            ],
        ),
        patch("asyncio.sleep", AsyncMock()),
    ):
        result = await search_many(["all:first", "all:second", "all:third"])

    assert len(result["papers"]) == 2, "a later refusal must discard earlier work"
    assert result["rate_limited"] is True


@pytest.mark.asyncio
async def test_fan_out_does_not_flag_an_ordinary_failure_as_rate_limited():
    """A 400 is our own bad query, not a throttled host, and must not stop the
    remaining queries."""
    calls: list[str] = []

    def _fetch(url: str) -> str:
        calls.append(url)
        if len(calls) == 1:
            raise FeedFetchError(url, 400)
        return SAMPLE_FEED

    with (
        patch("research_agent.discovery.arxiv_client._fetch_feed_xml", side_effect=_fetch),
        patch("asyncio.sleep", AsyncMock()),
    ):
        result = await search_many(["all:a", "all:b"])

    assert result["rate_limited"] is False
    assert len(calls) == 2, "the second query must still run"


@pytest.mark.asyncio
async def test_single_attempt_mode_surfaces_refusal_immediately():
    """The exact-match probe path: one attempt, so a refused status is the answer
    rather than something to retry."""
    calls: list[str] = []

    def _refuse(url: str) -> str:
        calls.append(url)
        raise FeedFetchError(url, 429)

    with (
        patch("research_agent.discovery.arxiv_client._fetch_feed_xml", side_effect=_refuse),
        patch("asyncio.sleep", AsyncMock()),
    ):
        result = await search_many(["all:q"], max_attempts=1)

    assert len(calls) == 1
    assert result["rate_limited"] is True


def test_fetch_strips_response_headers_from_a_successful_body():
    """-D - prepends headers to the body; leaving them in would break feed parsing
    on every successful request."""
    payload = SAMPLE_FEED
    body = f"HTTP/1.1 200 OK\r\ncontent-type: application/atom+xml\r\n\r\n{payload}"
    assert _strip_response_headers(body) == payload


def test_fetch_stripping_keeps_a_body_without_headers():
    assert _strip_response_headers(SAMPLE_FEED) == SAMPLE_FEED


# --- discovery result cache (Phase 2) ----------------------------------------


@pytest.mark.asyncio
async def test_search_arxiv_serves_a_cached_feed_without_network(monkeypatch):
    """A second lookup of the same query must not touch the wire at all."""
    with patch(
        "research_agent.discovery.arxiv_client._fetch_feed_xml",
        return_value=SAMPLE_FEED,
    ):
        first = await search_arxiv("RAG", max_results=5)
    assert first[0].fetched_at is not None

    with patch(
        "research_agent.discovery.arxiv_client._fetch_feed_xml",
        side_effect=AssertionError("cache hit must not hit the network"),
    ):
        again = await search_arxiv("RAG", max_results=5)

    assert [p.paper_id for p in again] == [p.paper_id for p in first]
    # Provenance survives the round-trip: the cached entries keep the timestamp
    # of the original fetch rather than the lookup time.
    assert again[0].fetched_at == first[0].fetched_at


@pytest.mark.asyncio
async def test_search_arxiv_persists_a_successful_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path)
    with patch(
        "research_agent.discovery.arxiv_client._fetch_feed_xml",
        return_value=SAMPLE_FEED,
    ):
        await search_arxiv("RAG", max_results=5)

    files = list((tmp_path / "arxiv").glob("*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text())
    assert len(payload["papers"]) == 2
    assert payload["papers"][0]["paper_id"] == "2401.12345"


@pytest.mark.asyncio
async def test_search_arxiv_refetches_an_expired_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path)
    with patch(
        "research_agent.discovery.arxiv_client._fetch_feed_xml",
        return_value=SAMPLE_FEED,
    ):
        await search_arxiv("RAG", max_results=5)
    path = next((tmp_path / "arxiv").glob("*.json"))
    stale = json.loads(path.read_text())
    stale["fetched_at"] = (
        datetime.now(UTC) - timedelta(hours=30)
    ).isoformat()
    path.write_text(json.dumps(stale))

    with patch(
        "research_agent.discovery.arxiv_client._fetch_feed_xml",
        return_value=SAMPLE_FEED,
    ) as fetch:
        again = await search_arxiv("RAG", max_results=5)
    assert fetch.call_count == 1
    assert len(again) == 2

    refreshed = json.loads(path.read_text())
    assert datetime.fromisoformat(refreshed["fetched_at"]) > datetime.now(
        UTC
    ) - timedelta(hours=1)


@pytest.mark.asyncio
async def test_search_arxiv_treats_a_corrupt_cache_as_a_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path)
    (tmp_path / "arxiv").mkdir()
    (tmp_path / "arxiv" / "0000.json").write_text("{not json")

    with patch(
        "research_agent.discovery.arxiv_client._fetch_feed_xml",
        return_value=SAMPLE_FEED,
    ):
        papers = await search_arxiv("RAG", max_results=5)
    assert len(papers) == 2


@pytest.mark.asyncio
async def test_search_arxiv_does_not_cache_an_empty_feed(tmp_path, monkeypatch):
    """An empty 200 could be a malformed feed or a transitional "no results":
    memorising it would turn a transient nothing into a permanent one."""
    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path)
    with patch(
        "research_agent.discovery.arxiv_client._fetch_feed_xml",
        return_value=EMPTY_FEED,
    ):
        papers = await search_arxiv("RAG", max_results=5)
    assert papers == []
    cache_dir = tmp_path / "arxiv"
    assert not cache_dir.exists() or list(cache_dir.iterdir()) == []


@pytest.mark.asyncio
async def test_search_arxiv_cache_key_is_per_url(tmp_path, monkeypatch):
    """max_results/start carve the same query differently, so they must not
    share a cache entry."""
    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path)
    with patch(
        "research_agent.discovery.arxiv_client._fetch_feed_xml",
        return_value=SAMPLE_FEED,
    ):
        await search_arxiv("RAG", max_results=5)
        await search_arxiv("RAG", max_results=25)
    assert len(list((tmp_path / "arxiv").glob("*.json"))) == 2
