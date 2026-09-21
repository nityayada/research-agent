from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from arxiv import Result as ArxivResult
from arxiv import Search as ArxivSearch

from research_agent.config.settings import settings
from research_agent.models.schemas import PaperMetadata


def _normalize_paper_id(paper_id: str) -> str:
    return paper_id.strip().lower()


def _normalize_title(title: str) -> str:
    return " ".join(title.strip().lower().split())


def _parse_authors(result: ArxivResult) -> list[str]:
    authors: list[str] = []
    for a in getattr(result, "authors", []) or []:
        name = str(getattr(a, "name", "") or "")
        if name and name != "":
            authors.append(name)
    return authors


def _extract_categories(result: ArxivResult) -> list[str]:
    cats: list[str] = []
    primary = getattr(result, "primary_category", None)
    if primary:
        cats.append(primary)
    for c in getattr(result, "categories", []) or []:
        name = getattr(c, "name", "") or str(c)
        if name and name not in cats:
            cats.append(name)
    return cats


def _result_to_paper(result: ArxivResult, fetched_at: datetime | None = None) -> PaperMetadata:
    paper_id = _normalize_paper_id(result.entry_id.split("/")[-1].split("v")[0])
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
    authors = _parse_authors(result)
    abstract = result.summary or ""
    categories = _extract_categories(result)
    arxiv_url = f"https://arxiv.org/abs/{paper_id}"
    pdf_url = result.pdf_url

    return PaperMetadata(
        paper_id=paper_id,
        title=title,
        authors=authors,
        abstract=abstract,
        published_date=published,
        updated_date=updated,
        categories=categories,
        arxiv_url=arxiv_url,
        pdf_url=pdf_url,
        fetched_at=fetched_at or datetime.now(UTC),
    )


async def search_arxiv(query: str, max_results: int = 25) -> list[PaperMetadata]:
    papers: list[PaperMetadata] = []
    delay = settings.ARXIV_DELAY
    for attempt in range(3):
        try:
            search = ArxivSearch(
                query=query,
                max_results=max_results,
                sort_by=ArxivSearch.SortCriterion.Relevance,
                sort_order=ArxivSearch.SortOrder.Descending,
            )
            results = list(await search.results())
            fetched_at = datetime.now(UTC)
            papers = [_result_to_paper(r, fetched_at) for r in results]
            return papers
        except Exception:
            if attempt < 2:
                await asyncio.sleep(delay * (attempt + 1))
            else:
                raise
    return papers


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
