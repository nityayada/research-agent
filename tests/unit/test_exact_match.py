"""Unit tests for exact paper-title detection."""

from unittest.mock import AsyncMock, patch

import pytest

from research_agent.config.settings import settings
from research_agent.discovery import exact_match
from research_agent.discovery.exact_match import (
    find_exact_title_matches,
    normalize_title,
    select_unique_exact_match,
)
from research_agent.models.schemas import PaperMetadata


def make_paper(paper_id: str, title: str) -> PaperMetadata:
    return PaperMetadata(
        paper_id=paper_id,
        title=title,
        authors=["A"],
        abstract="a",
        pdf_url=f"https://arxiv.org/pdf/{paper_id}",
    )


def test_normalize_title_folds_case_whitespace_and_edge_punctuation():
    assert normalize_title("Attention  Is All You Need") == "attention is all you need"
    assert normalize_title('"Attention Is All You Need."') == "attention is all you need"
    assert normalize_title("  ") == ""


def test_find_exact_title_matches_ignores_substring_lookalikes():
    # arXiv ti: is a phrase substring match, so these all come back for the
    # query "Attention Is All You Need" — only one is the paper we mean.
    papers = [
        make_paper("1", "Attention Is All You Need"),
        make_paper("2", "Attention is All You Need? Good Embeddings Beat"),
        make_paper("3", "Forget Attention: All You Need is Sparse"),
        make_paper("4", "attention is all you need"),  # case differs only
    ]
    matches = find_exact_title_matches(papers, "Attention Is All You Need")
    assert [p.paper_id for p in matches] == ["1", "4"]


def test_select_unique_exact_match_returns_the_single_exact_title():
    papers = [make_paper("2", "Attention is All You Need? Good Embeddings"),
              make_paper("1", "Attention Is All You Need")]
    assert select_unique_exact_match(papers, "Attention Is All You Need").paper_id == "1"


def test_select_unique_exact_match_refuses_to_guess_between_duplicates():
    # Two exact matches means a genuinely ambiguous title; picking one silently
    # would be a guess, so fall back to field mode.
    papers = [make_paper("1", "Attention Is All You Need"),
              make_paper("2", "Attention Is All You Need")]
    assert select_unique_exact_match(papers, "Attention Is All You Need") is None


def test_select_unique_exact_match_returns_none_for_lookalikes_only():
    papers = [make_paper("2", "Attention is All You Need? Good Embeddings")]
    assert select_unique_exact_match(papers, "Attention Is All You Need") is None


def test_select_unique_exact_match_handles_empty_query():
    assert select_unique_exact_match([make_paper("1", "X")], "   ") is None


@pytest.mark.asyncio
async def test_detect_returns_the_exact_match_from_search_results():
    papers = [make_paper("2", "Attention is All You Need? Good Embeddings"),
              make_paper("1", "Attention Is All You Need")]
    with patch.object(
        exact_match, "search_many", AsyncMock(return_value={"papers": papers})
    ):
        found = await exact_match.detect_exact_paper_match("Attention Is All You Need")
    assert found is not None and found.paper_id == "1"


@pytest.mark.asyncio
async def test_detect_uses_a_single_title_scoped_query():
    with patch.object(
        exact_match, "search_many", AsyncMock(return_value={"papers": []})
    ) as fake:
        await exact_match.detect_exact_paper_match("Attention Is All You Need")
    queries = fake.await_args.args[0]
    assert queries == ['ti:"Attention Is All You Need"']


@pytest.mark.asyncio
async def test_detect_never_raises_on_search_failure():
    # No confident match simply means "run it as a field query".
    with patch.object(
        exact_match, "search_many", AsyncMock(side_effect=RuntimeError("arxiv down"))
    ):
        assert await exact_match.detect_exact_paper_match("RAG") is None


@pytest.mark.asyncio
async def test_detect_skips_lookup_for_blank_topic():
    with patch.object(exact_match, "search_many", AsyncMock()) as fake:
        assert await exact_match.detect_exact_paper_match("   ") is None
    fake.assert_not_awaited()


# --------------------------------------------------------------------------
# The probe is on the POST /research critical path, so it must be bounded twice
# and must be able to explain itself
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_probe_spends_only_one_attempt():
    """The probe is a convenience. arXiv answering 429 must not make it consume
    the 30s + 60s discovery backoff before the request can even be accepted."""
    with patch.object(
        exact_match, "search_many", AsyncMock(return_value={"papers": []})
    ) as fake:
        await exact_match.probe_exact_paper_match("RAG")
    assert fake.await_args.kwargs["max_attempts"] == 1


@pytest.mark.asyncio
async def test_probe_gives_up_at_the_configured_timeout():
    """A hung arXiv must cost one timeout, not the full retry ladder. This is the
    case that surfaced as ECONNRESET and a "backend unreachable" message."""
    import asyncio

    async def _hang(*args, **kwargs):
        await asyncio.sleep(60)
        return {"papers": []}

    with (
        patch.object(settings, "EXACT_MATCH_TIMEOUT", 0.05),
        patch.object(exact_match, "search_many", _hang),
    ):
        probe = await exact_match.probe_exact_paper_match("RAG")
    assert probe.match is None
    assert probe.timed_out is True


@pytest.mark.asyncio
async def test_probe_reports_rate_limiting_separately_from_no_match():
    """No match and "arXiv refused us" both yield no paper, but only the second
    one predicts a thin run, so the caller can warn about it."""
    with patch.object(
        exact_match,
        "search_many",
        AsyncMock(return_value={"papers": [], "errors": ["skipped"], "rate_limited": True}),
    ):
        probe = await exact_match.probe_exact_paper_match("RAG")
    assert probe.match is None
    assert probe.rate_limited is True


@pytest.mark.asyncio
async def test_probe_does_not_call_a_plain_query_failure_a_rate_limit():
    """A non-rate-limit error must not raise the rate-limit warning: warning on
    every DNS blip would make users ignore the one that matters."""
    with patch.object(
        exact_match,
        "search_many",
        AsyncMock(return_value={"papers": [], "errors": ["query='ti:\"RAG\"': DNS"], "rate_limited": False}),
    ):
        probe = await exact_match.probe_exact_paper_match("RAG")
    assert probe.rate_limited is False


@pytest.mark.asyncio
async def test_probe_does_not_call_a_miss_rate_limited():
    """A genuine 'this is not a paper title' answer must not be reported as a
    rate limit, or every field run would warn about arXiv."""
    with patch.object(
        exact_match, "search_many", AsyncMock(return_value={"papers": [], "errors": []})
    ):
        probe = await exact_match.probe_exact_paper_match("RAG")
    assert probe.rate_limited is False
    assert probe.timed_out is False


@pytest.mark.asyncio
async def test_probe_still_returns_a_real_match():
    papers = [make_paper("1", "Attention Is All You Need")]
    with patch.object(exact_match, "search_many", AsyncMock(return_value={"papers": papers})):
        probe = await exact_match.probe_exact_paper_match("Attention Is All You Need")
    assert probe.match is not None and probe.match.paper_id == "1"
    assert probe.rate_limited is False


def test_detect_wrapper_still_returns_a_bare_match():
    """detect_exact_paper_match is the existing public helper; the richer result
    must not change what it returns."""

    async def _run():
        with patch.object(
            exact_match, "search_many", AsyncMock(return_value={"papers": []})
        ):
            return await exact_match.detect_exact_paper_match("RAG")

    import asyncio

    assert asyncio.run(_run()) is None
