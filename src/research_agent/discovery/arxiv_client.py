"""arXiv discovery over plain HTTP.

Why not the ``arxiv`` package? Its Python-``requests`` transport gets
HTTP 406 from arXiv's edge on this network while ``curl`` succeeds
consistently (same URL, same headers) — the block keys on the TLS
fingerprint, so no amount of pacing or retries through that stack can
fix it. We therefore fetch the Atom feed with ``curl`` (ships with
macOS/Linux) and parse it with stdlib ``xml.etree``.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote_plus

from research_agent.config.settings import settings
from research_agent.models.schemas import PaperMetadata

API_BASE = "https://export.arxiv.org/api/query"
CURL_TIMEOUT = 30

_ATOM_NS = "http://www.w3.org/2005/Atom"
_ARXIV_NS = "http://arxiv.org/schemas/atom"

# HTTP statuses that mean "slow down", not "bad request".
_RATE_LIMIT_STATUS = {406, 429, 503}
# Plus "no HTTP response at all" (timeout / connection reset / DNS): transient.
_TRANSIENT_STATUS = _RATE_LIMIT_STATUS | {0}
# Exponential backoff for rate-limited requests: 30s, 60s, then give up.
_RATE_LIMIT_BACKOFF_BASE = 30.0
_RATE_LIMIT_ATTEMPTS = 3


class FeedFetchError(Exception):
    def __init__(self, url: str, status: int):
        super().__init__(f"Page request resulted in HTTP {status} ({url})")
        self.url = url
        self.status = status


def _normalize_paper_id(paper_id: str) -> str:
    return paper_id.strip().lower()


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


# arXiv query field prefixes. Queries that already carry one (e.g. the
# canonical-title pass builds 'ti:"Attention Is All You Need"') must NOT be
# wrapped in another all:"..." — arXiv would mangle the nested quotes into a
# fuzzy term match instead of an exact title search.
_QUERY_FIELD_PREFIXES = {"all", "ti", "abs", "au", "cat", "co", "jr", "rn"}


def _field_prefixed(query: str) -> bool:
    head = query.split(":", 1)[0].strip().lower() if ":" in query else ""
    return head in _QUERY_FIELD_PREFIXES


def _build_query_url(
    query: str, max_results: int, start: int = 0, categories: list[str] | None = None
) -> str:
    # NOTE on arXiv ToU "pagination slicing" (1,000-2,000 per page): that rule
    # targets bulk harvesting. We run relevance-ranked *search*, where small
    # slices are politer to the servers, so callers request 25/page and page
    # further with `start` only when more results are actually needed.
    if categories:
        cat_expr = "(" + " OR ".join(f"cat:{c}" for c in categories) + ")"
        search_query = f'{query} AND {cat_expr}' if _field_prefixed(query) else f'all:"{query}" AND {cat_expr}'
    else:
        search_query = query if _field_prefixed(query) else f'all:"{query}"'
    params = (
        f"search_query={quote_plus(search_query)}"
        f"&id_list="
        f"&sortBy=relevance&sortOrder=descending"
        f"&start={start}&max_results={max_results}"
    )
    return f"{API_BASE}?{params}"


def _find_curl() -> str | None:
    """Locate a working curl binary.

    ``shutil.which`` alone is not enough: broken third-party installs
    (e.g. XAMPP's non-executable curl shadowing PATH) must be skipped,
    so every candidate is probed before use.
    """
    seen: set[str] = set()
    candidates = ["/usr/bin/curl", "/opt/homebrew/bin/curl", shutil.which("curl") or ""]
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        try:
            proc = subprocess.run(
                [candidate, "--version"], capture_output=True, timeout=10, check=False
            )
            if proc.returncode == 0:
                return candidate
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def _fetch_feed_xml(url: str) -> str:
    curl = _find_curl()
    if curl is None:
        raise RuntimeError("curl is required for arXiv discovery but was not found on PATH")
    try:
        proc = subprocess.run(
            [
                curl,
                "-sS",
                "-A",
                settings.arxiv_user_agent,
                "--max-time",
                str(CURL_TIMEOUT),
                "-w",
                "\n%{http_code}",
                url,
            ],
            capture_output=True,
            text=True,
            timeout=CURL_TIMEOUT + 10,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise FeedFetchError(url, 0) from exc
    if proc.returncode != 0:
        raise FeedFetchError(url, 0)
    body, _, status = proc.stdout.rpartition("\n")
    if not status.strip().isdigit() or int(status) != 200:
        raise FeedFetchError(url, int(status) if status.strip().isdigit() else 0)
    return body


def _entry_text(entry: ET.Element, tag: str, ns: str = _ATOM_NS) -> str:
    el = entry.find(f"{{{ns}}}{tag}")
    return _clean(el.text) if el is not None and el.text else ""


def _parse_feed(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    entries: list[dict] = []
    for entry in root.findall(f"{{{_ATOM_NS}}}entry"):
        authors = [
            _clean(a.findtext(f"{{{_ATOM_NS}}}name", ""))
            for a in entry.findall(f"{{{_ATOM_NS}}}author")
        ]
        categories = [
            c.get("term", "") for c in entry.findall(f"{{{_ATOM_NS}}}category") if c.get("term")
        ]
        primary_el = entry.find(f"{{{_ARXIV_NS}}}primary_category")
        primary = primary_el.get("term", "") if primary_el is not None else ""
        pdf_url: str | None = None
        for link in entry.findall(f"{{{_ATOM_NS}}}link"):
            href = link.get("href", "")
            if not href:
                continue
            if link.get("title") == "pdf" or "pdf" in (link.get("type", "") or ""):
                pdf_url = href
                break
        entry_id = _entry_text(entry, "id")
        short = entry_id.split("/abs/")[-1].split("v")[0]
        entries.append(
            {
                "paper_id": _normalize_paper_id(short),
                "title": _entry_text(entry, "title"),
                "authors": [a for a in authors if a],
                "abstract": _entry_text(entry, "summary"),
                "published_date": _entry_text(entry, "published")[:10] or None,
                "updated_date": _entry_text(entry, "updated")[:10] or None,
                "categories": ([primary] if primary else [])
                + [c for c in categories if c != primary],
                "arxiv_url": f"https://arxiv.org/abs/{short.split('v')[0]}",
                "pdf_url": pdf_url or f"https://arxiv.org/pdf/{short.split('v')[0]}.pdf",
            }
        )
    return entries


def _entry_to_paper(entry: dict, fetched_at: datetime | None = None) -> PaperMetadata:
    return PaperMetadata(
        paper_id=entry["paper_id"],
        title=entry["title"],
        authors=entry["authors"],
        abstract=entry["abstract"],
        published_date=entry["published_date"],
        updated_date=entry["updated_date"],
        categories=entry["categories"],
        arxiv_url=entry["arxiv_url"],
        pdf_url=entry["pdf_url"],
        fetched_at=fetched_at or datetime.now(UTC),
    )


async def _fetch_query(query: str, max_results: int, start: int = 0) -> list[PaperMetadata]:
    url = _build_query_url(
        query, max_results, start, categories=settings.arxiv_category_list
    )
    xml_text = await asyncio.to_thread(_fetch_feed_xml, url)
    fetched_at = datetime.now(UTC)
    return [_entry_to_paper(e, fetched_at) for e in _parse_feed(xml_text)]


async def search_arxiv(query: str, max_results: int = 25, start: int = 0) -> list[PaperMetadata]:
    delay = settings.ARXIV_DELAY
    for attempt in range(_RATE_LIMIT_ATTEMPTS):
        try:
            return await _fetch_query(query, max_results, start)
        except FeedFetchError as exc:
            # Transient failures (rate limits + no-response timeouts) get
            # exponential backoff; hard HTTP errors fail fast.
            if exc.status in _TRANSIENT_STATUS and attempt < _RATE_LIMIT_ATTEMPTS - 1:
                await asyncio.sleep(_RATE_LIMIT_BACKOFF_BASE * (2**attempt))
                continue
            raise
        except Exception:
            if attempt < _RATE_LIMIT_ATTEMPTS - 1:
                await asyncio.sleep(delay * (attempt + 1))
            else:
                raise
    return []


async def search_many(queries: list[str], max_results_per_query: int = 25) -> dict[str, Any]:
    all_papers: list[PaperMetadata] = []
    per_query: dict[str, list[PaperMetadata]] = {}
    errors: list[str] = []
    for i, query in enumerate(queries):
        # Polite pacing between queries (arXiv asks for ~1 request per 3s).
        if i > 0:
            await asyncio.sleep(settings.ARXIV_DELAY)
        try:
            papers = await search_arxiv(query, max_results_per_query)
            per_query[query] = papers
            all_papers.extend(papers)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"query='{query}': {exc}")
    return {
        "papers": all_papers,
        "per_query": per_query,
        "errors": errors,
        "raw_count": len(all_papers),
    }
