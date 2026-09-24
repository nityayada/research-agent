from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from arxiv import Client as ArxivClient
from arxiv import Result as ArxivResult
from arxiv import Search as ArxivSearch
from arxiv import SortCriterion, SortOrder

from research_agent.config.settings import settings
from research_agent.models.schemas import PaperMetadata


def _normalize_paper_id(paper_id: str) -> str:
    return paper_id.strip().lower()


def _normalize_title(title: str) -> str:
    return " ".join(title.strip().lower().split())


def _short_id(result: ArxivResult) -> str:
    try:
        short = result.get_short_id()
    except Exception:  # noqa: BLE001
        short = result.entry_id.split("/")[-1]
    return short.split("v")[0]


def _pdf_url(result: ArxivResult, paper_id: str) -> str | None:
    for link in getattr(result, "links", []) or []:
        href = getattr(link, "href", "")
        title = (getattr(link, "title", "") or "").lower()
        content_type = (getattr(link, "content_type", "") or "").lower()
        if not href:
            continue
        if title == "pdf" or "pdf" in content_type:
            return href
    if paper_id:
        return f"https://arxiv.org/pdf/{paper_id}.pdf"
    return None


def _parse_authors(result: ArxivResult) -> list[str]:
    authors: list[str] = []
    for a in getattr(result, "authors", []) or []:
        name = str(getattr(a, "name", "") or "")
        if name:
            authors.append(name)
    return authors


def _extract_categories(result: ArxivResult) -> list[str]:
    cats: list[str] = []
    primary = getattr(result, "primary_category", None)
    if primary:
        cats.append(str(primary))
    for c in getattr(result, "categories", []) or []:
        name = getattr(c, "name", None) or str(c)
        if name and name not in cats:
            cats.append(name)
    return cats


def _result_to_paper(result: ArxivResult, fetched_at: datetime | None = None) -> PaperMetadata:
    paper_id = _normalize_paper_id(_short_id(result))
    title = result.title or ""
    published = None
    published_dt = getattr(result, "published", None)
    if published_dt is not None:
        try:
            published = published_dt.strftime("%Y-%m-%d")
        except Exception:  # noqa: BLE001
            published = None
    updated = None
    updated_dt = getattr(result, "updated", None)
    if updated_dt is not None:
        try:
            updated = updated_dt.strftime("%Y-%m-%d")
        except Exception:  # noqa: BLE001
            updated = None
    abstract = result.summary or ""
    categories = _extract_categories(result)

    return PaperMetadata(
        paper_id=paper_id,
        title=title,
        authors=_parse_authors(result),
        abstract=abstract,
        published_date=published,
        updated_date=updated,
        categories=categories,
        arxiv_url=f"https://arxiv.org/abs/{paper_id}",
        pdf_url=_pdf_url(result, paper_id),
        fetched_at=fetched_at or datetime.now(UTC),
    )


def _fetch_sync(query: str, max_results: int) -> list[ArxivResult]:
    client = ArxivClient(
        page_size=min(max_results, 100),
        delay_seconds=settings.ARXIV_DELAY,
        num_retries=3,
    )
    search = ArxivSearch(
        query=query,
        max_results=max_results,
        sort_by=SortCriterion.Relevance,
        sort_order=SortOrder.Descending,
    )
    return list(client.results(search))


async def search_arxiv(query: str, max_results: int = 25) -> list[PaperMetadata]:
    delay = settings.ARXIV_DELAY
    for attempt in range(3):
        try:
            results = await asyncio.to_thread(_fetch_sync, query, max_results)
            fetched_at = datetime.now(UTC)
            return [_result_to_paper(r, fetched_at) for r in results]
        except Exception:
            if attempt < 2:
                await asyncio.sleep(delay * (attempt + 1))
            else:
                raise
    return []


async def search_many(queries: list[str], max_results_per_query: int = 25) -> dict[str, Any]:
    all_papers: list[PaperMetadata] = []
    per_query: dict[str, list[PaperMetadata]] = {}
    errors: list[str] = []
    for query in queries:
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
