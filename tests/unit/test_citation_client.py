"""Unit tests for Semantic Scholar citation enrichment (HTTP mocked)."""

import json

import httpx
import pytest

from research_agent.discovery.citation_client import enrich_citations


def _body_ids(request: httpx.Request) -> list[str]:
    return json.loads(request.content)["ids"]


def _s2_entry(paper_id: str, count: int) -> dict:
    return {
        "paperId": f"hash-{paper_id}",
        "externalIds": {"ArXiv": paper_id},
        "title": f"Paper {paper_id}",
        "citationCount": count,
    }


@pytest.mark.asyncio
async def test_enrich_citations_maps_arxiv_ids():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = _body_ids(request)
        assert payload == ["arXiv:1706.03762", "arXiv:2103.00112"]
        return httpx.Response(
            200,
            json=[
                _s2_entry("1706.03762", 193782),
                _s2_entry("2103.00112", 2291),
            ],
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        counts = await enrich_citations(["1706.03762", "2103.00112"], client=client)
    finally:
        await client.aclose()
    assert counts == {"1706.03762": 193782, "2103.00112": 2291}


@pytest.mark.asyncio
async def test_enrich_citations_handles_version_and_case():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[_s2_entry("1706.03762v7", 5), _s2_entry("2501.05475", 9)],
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        counts = await enrich_citations(["1706.03762", "2501.05475"], client=client)
    finally:
        await client.aclose()
    assert counts == {"1706.03762": 5, "2501.05475": 9}


@pytest.mark.asyncio
async def test_enrich_citations_chunks_requests():
    seen: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        batch = _body_ids(request)
        seen.append(batch)
        return httpx.Response(
            200,
            json=[_s2_entry(pid.split(":")[1], 10) for pid in batch],
        )

    ids = [f"25{i:04d}.0000{i}" for i in range(95)]
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        counts = await enrich_citations(ids, client=client)
    finally:
        await client.aclose()
    assert len(seen) == 2
    assert all(len(b) <= 90 for b in seen)
    assert len(counts) == 95


@pytest.mark.asyncio
async def test_enrich_citations_failure_returns_empty():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        errors: list[str] = []
        counts = await enrich_citations(["1706.03762"], client=client, errors=errors)
    finally:
        await client.aclose()
    assert counts == {}
    # cited_count=0 must come with a reason, not silence.
    assert any("boom" in e for e in errors)


@pytest.mark.asyncio
async def test_enrich_citations_empty_input():
    counts = await enrich_citations([])
    assert counts == {}


@pytest.mark.asyncio
async def test_enrich_citations_null_entries_skipped():
    # S2 returns `null` for ids it doesn't know; those must be skipped.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[_s2_entry("1706.03762", 100), None])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        counts = await enrich_citations(["1706.03762", "9999.99999"], client=client)
    finally:
        await client.aclose()
    assert counts == {"1706.03762": 100}
