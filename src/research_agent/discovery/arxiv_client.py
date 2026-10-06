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
import hashlib
import json
import logging
import shutil
import subprocess
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from research_agent.config.settings import settings
from research_agent.models.schemas import PaperMetadata
from research_agent.utils import timing

logger = logging.getLogger(__name__)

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
# arXiv's Retry-After is authoritative but still bounded here, so a stray large
# value cannot silently turn one search into a multi-minute wait.
_MAX_RETRY_AFTER = 120.0


class FeedFetchError(Exception):
    def __init__(self, url: str, status: int, retry_after: float | None = None):
        super().__init__(f"Page request resulted in HTTP {status} ({url})")
        self.url = url
        self.status = status
        # Seconds arXiv asked us to wait, when it said so. Their guidance beats
        # our own backoff guess: guessing shorter is what keeps an IP limited.
        self.retry_after = retry_after


class _RateLimited(Exception):
    """Raised internally once arXiv has refused us and retrying would be rude.

    Distinct from FeedFetchError because the consequence differs: a failed single
    query is recoverable, while a rate-limited *host* means every remaining query
    in the fan-out will be refused too. Retrying each of six queries on its own
    ladder is what turned a rate limit into a fifteen-minute run that stayed
    rate-limited throughout.
    """

    def __init__(self, retry_after: float | None = None):
        super().__init__("arXiv is rate limiting this network")
        self.retry_after = retry_after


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


def _parse_retry_after(headers: str | None) -> float | None:
    """Seconds from a Retry-After header, when arXiv sends one.

    Only the delta-seconds form is honoured; an HTTP-date would need clock-skew
    handling for a value arXiv does not currently send.
    """
    for line in (headers or "").splitlines():
        name, _, value = line.partition(":")
        if name.strip().lower() != "retry-after":
            continue
        try:
            seconds = float(value.strip())
        except ValueError:
            return None
        return max(0.0, min(seconds, _MAX_RETRY_AFTER))
    return None


def _strip_response_headers(body: str) -> str:
    """Drop the header block that ``-D -`` prepends to the response body.

    Extracted because getting this wrong breaks feed parsing on *every*
    successful request rather than only on failures, and it has to be right on
    both line-ending conventions curl may emit.
    """
    marker = body.find("\r\n\r\n")
    if marker != -1:
        # The CRLF form is four characters, so the offset must be the length of
        # the separator actually found; a hard-coded 2 leaves a stray CRLF on
        # the front of the XML.
        return body[marker + 4 :]
    marker = body.find("\n\n")
    return body[marker + 2 :] if marker != -1 else body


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
                # Dump response headers so a refusal can carry arXiv's own
                # Retry-After advice instead of being answered by our guess.
                "-D",
                "-",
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
        code = int(status) if status.strip().isdigit() else 0
        raise FeedFetchError(url, code, _parse_retry_after(body))
    # -D - prepends the headers to the body; on success they must not be parsed
    # as feed content.
    return _strip_response_headers(body)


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


# --- Discovery result cache (Phase 2) --------------------------------------
# A clean arXiv feed for a fixed query is deterministic enough to serve later
# fan-outs and the exact-title probe without a second round-trip. Keyed by the
# full URL (query + categories + start + max_results), stored under the
# parsed-text cache so a throwaway PARSED_CACHE_DIR keeps a cold measurement
# cold. Only successful *non-empty* 200s are cached: an empty 200 could be a
# malformed feed or a transitional "no results yet" and must not be memorised,
# and errors never reach the cache at all.

def _cache_path(url: str) -> Path:
    digest = hashlib.sha256(url.encode()).hexdigest()
    return settings.arxiv_cache_dir / f"{digest}.json"


def _read_cached_papers(url: str) -> list[PaperMetadata] | None:
    """Cached papers for this exact URL, or None on any miss/staleness."""
    path = _cache_path(url)
    try:
        if not path.is_file():
            return None
        raw = json.loads(path.read_text())
        fetched_at = datetime.fromisoformat(raw["fetched_at"])
        if (datetime.now(UTC) - fetched_at).total_seconds() > settings.ARXIV_CACHE_HOURS * 3600:
            return None
        return [_entry_to_paper(e, fetched_at) for e in raw["papers"]]
    except Exception:  # noqa: BLE001 - a corrupt/unreadable cache is a miss
        return None


def _write_cached_papers(
    url: str, papers: list[PaperMetadata], fetched_at: datetime
) -> None:
    """Persist a successful non-empty fetch. Best-effort: discovery must never
    fail because a cache write did."""
    if not papers:
        return
    try:
        path = _cache_path(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        transient = path.with_suffix(".tmp")
        # fetched_at is stored run-level and restored on read, so drop it from
        # the per-paper dicts (json cannot serialize the datetime anyway).
        papers_serializable = [
            {k: v for k, v in p.model_dump().items() if k != "fetched_at"}
            for p in papers
        ]
        transient.write_text(
            json.dumps(
                {
                    "fetched_at": fetched_at.isoformat(),
                    "papers": papers_serializable,
                }
            )
        )
        transient.replace(path)
    except Exception:  # best-effort: discovery must never fail because a cache
        # write did; the next lookup simply refetches.
        logger.debug("arxiv result cache write failed", exc_info=True)


async def _fetch_query(query: str, max_results: int, start: int = 0) -> list[PaperMetadata]:
    url = _build_query_url(
        query, max_results, start, categories=settings.arxiv_category_list
    )
    xml_text = await asyncio.to_thread(_fetch_feed_xml, url)
    fetched_at = datetime.now(UTC)
    return [_entry_to_paper(e, fetched_at) for e in _parse_feed(xml_text)]


def _backoff_for(exc: FeedFetchError, attempt: int) -> float:
    """How long to wait after a refused request.

    arXiv's own ``Retry-After`` wins when present: our exponential guess is only
    a fallback, and guessing *shorter* than the server asked is precisely what
    keeps an IP throttled.
    """
    if exc.retry_after is not None:
        return exc.retry_after
    return _RATE_LIMIT_BACKOFF_BASE * (2**attempt)


async def search_arxiv(
    query: str, max_results: int = 25, start: int = 0, max_attempts: int | None = None
) -> list[PaperMetadata]:
    url = _build_query_url(
        query, max_results, start, categories=settings.arxiv_category_list
    )
    cached = _read_cached_papers(url)
    if cached is not None:
        return cached
    delay = settings.ARXIV_DELAY
    attempts = max_attempts or _RATE_LIMIT_ATTEMPTS
    for attempt in range(attempts):
        try:
            papers = await _fetch_query(query, max_results, start)
            if papers:
                _write_cached_papers(url, papers, papers[0].fetched_at)
            return papers
        except FeedFetchError as exc:
            # Transient failures (rate limits + no-response timeouts) get
            # exponential backoff; hard HTTP errors fail fast. The ladder itself
            # is unchanged: a single 429 can be transient, and giving up on the
            # first one would lose recoverable results.
            if exc.status in _TRANSIENT_STATUS and attempt < attempts - 1:
                with timing.stage("arxiv_backoff_wait"):
                    await asyncio.sleep(_backoff_for(exc, attempt))
                continue
            raise
        except Exception:
            if attempt < attempts - 1:
                with timing.stage("arxiv_backoff_wait"):
                    await asyncio.sleep(delay * (attempt + 1))
            else:
                raise
    return []


def _rate_limit_hint(retry_after: float | None) -> str:
    if retry_after is not None:
        return f"arXiv suggested waiting {retry_after:.0f}s"
    return "arXiv rate-limited this network; try again in a few minutes"


async def search_many(
    queries: list[str],
    max_results_per_query: int = 25,
    max_attempts: int | None = None,
) -> dict[str, Any]:
    all_papers: list[PaperMetadata] = []
    per_query: dict[str, list[PaperMetadata]] = {}
    errors: list[str] = []
    for i, query in enumerate(queries):
        # Polite pacing between queries (arXiv asks for ~1 request per 3s).
        if i > 0:
            await asyncio.sleep(settings.ARXIV_DELAY)
        rate_limited: _RateLimited | None = None
        try:
            papers = await search_arxiv(query, max_results_per_query, max_attempts=max_attempts)
            per_query[query] = papers
            all_papers.extend(papers)
        except FeedFetchError as exc:
            # A refused status *after* the full retry ladder is not one more
            # failed query; it means the host is throttling us. Flag it for the
            # handler below instead of recording a lone error, because the
            # remaining queries would burn the same ladder being refused.
            if exc.status in _RATE_LIMIT_STATUS:
                rate_limited = _RateLimited(exc.retry_after)
            else:
                errors.append(f"query='{query}': {exc}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"query='{query}': {exc}")

        if rate_limited is not None:
            # Stop rather than issuing the rest of the fan-out into a wall: that
            # adds minutes to a run that cannot succeed and keeps the IP
            # throttled longer. The wait is reported so the caller can say when a
            # retry would actually help.
            hint = _rate_limit_hint(rate_limited.retry_after)
            for skipped in queries[i:]:
                errors.append(f"query='{skipped}': skipped, {hint}")
            break
    return {
        "papers": all_papers,
        "per_query": per_query,
        "errors": errors,
        "raw_count": len(all_papers),
        # An explicit flag, not a scan of the error strings: only a refused
        # status means the host is throttling us, and a DNS blip or a 400 from
        # our own malformed query must not be reported as a rate limit.
        "rate_limited": rate_limited is not None,
    }
