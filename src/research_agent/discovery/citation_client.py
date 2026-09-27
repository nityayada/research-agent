"""Citation enrichment from Semantic Scholar (no API key required).

arXiv's keyword relevance carries no citation signal, so milestone papers
regularly lose ranking to newer near-duplicates. We enrich every candidate with
a citation count and let ranking blend it in (``CITATION_WEIGHT``).

S2's batch lookup is keyed on arXiv IDs directly — unlike OpenAlex's per-DOI
lookup, it correctly resolves preprints that lack a ``10.48550/arxiv.*`` DOI
(e.g. Vaswani et al. 2017 -> ~194k citations). No external key is needed for
the modest batch sizes we use (1-3 requests per run).

Fully optional: any failure logs a warning and returns nothing; discovery goes
on regardless.
"""

from __future__ import annotations

import asyncio
import logging

import httpx

_log = logging.getLogger(__name__)

_BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
_MAX_IDS_PER_REQUEST = 90
_TIMEOUT = 25.0
_ATTEMPTS = 4
_RETRYABLE = {429, 500, 502, 503, 504}


def _chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _arxiv_key_from_response(entry: dict) -> str | None:
    arxiv = ((entry.get("externalIds") or {}).get("ArXiv") or "").split(":", 1)[-1]
    arxiv = arxiv.strip().lower().split("v")[0]
    return arxiv or None


async def enrich_citations(
    paper_ids: list[str],
    client: httpx.AsyncClient | None = None,
    errors: list[str] | None = None,
) -> dict[str, int]:
    """Map lowercase arXiv IDs -> citation counts. Never raises; on failure
    appends the reason to `errors` (when given) so the pipeline can say why
    instead of silently ranking with cited_count=0."""
    ids = [pid for pid in paper_ids if pid and pid.strip()]
    ids = list(dict.fromkeys(pid.strip().lower() for pid in ids))
    if not ids:
        return {}

    counts: dict[str, int] = {}
    own_client = client is None
    if own_client:
        client = httpx.AsyncClient(timeout=_TIMEOUT)

    async def _lookup(batch: list[str]) -> None:
        payload = {"ids": [f"arXiv:{pid}" for pid in batch]}
        params = {"fields": "title,citationCount,externalIds"}
        resp = None
        for attempt in range(_ATTEMPTS):
            resp = await client.post(_BASE_URL, params=params, json=payload)
            if resp.status_code in (200, 404):
                break
            if resp.status_code in _RETRYABLE and attempt < _ATTEMPTS - 1:
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
            resp.raise_for_status()
        if resp.status_code != 200:
            resp.raise_for_status()
        for entry in resp.json():
            if not isinstance(entry, dict):
                continue  # S2 returns null for unknown ids
            arxiv_id = _arxiv_key_from_response(entry)
            if arxiv_id:
                counts[arxiv_id] = int(entry.get("citationCount", 0))

    try:
        await asyncio.gather(*(_lookup(batch) for batch in _chunks(ids, _MAX_IDS_PER_REQUEST)))
    except Exception as exc:  # noqa: BLE001
        reason = f"Semantic Scholar citation enrichment failed: {type(exc).__name__}: {exc}"
        _log.warning(reason)
        if errors is not None:
            errors.append(reason)
        return {}
    finally:
        if own_client:
            await client.aclose()

    return counts
