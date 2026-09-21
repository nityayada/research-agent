from __future__ import annotations

import re
from collections import OrderedDict

from research_agent.models.schemas import PaperMetadata


def _normalize_paper_id(paper_id: str) -> str:
    normalized = paper_id.strip().lower()
    if normalized.endswith("v2") and "." in normalized:
        base = normalized.rsplit("v", 1)[0]
        if base and base[-1].isdigit():
            return base
    return normalized


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.strip().lower())


def _first_author_lastname(paper: PaperMetadata) -> str:
    if paper.authors:
        first = paper.authors[0]
        parts = first.strip().split()
        if parts:
            return parts[-1].lower()
    return ""


def _year_from_date(date_str: str | None) -> str:
    if date_str and len(date_str) >= 4:
        return date_str[:4]
    return ""


def _fuzzy_key(paper: PaperMetadata) -> str:
    title_norm = _normalize_title(paper.title)[:80]
    author = _first_author_lastname(paper)
    year = _year_from_date(paper.published_date)
    return f"{title_norm}|{author}|{year}"


def deduplicate(papers: list[PaperMetadata]) -> tuple[list[PaperMetadata], int]:
    seen_ids: dict[str, PaperMetadata] = OrderedDict()
    seen_titles: dict[str, PaperMetadata] = OrderedDict()
    seen_fuzzy: dict[str, PaperMetadata] = OrderedDict()
    removed = 0

    for paper in papers:
        pid = _normalize_paper_id(paper.paper_id)
        title_norm = _normalize_title(paper.title)
        fkey = _fuzzy_key(paper)

        if pid and pid in seen_ids:
            removed += 1
            continue
        if title_norm and title_norm in seen_titles:
            removed += 1
            continue
        if fkey and fkey in seen_fuzzy:
            removed += 1
            continue

        seen_ids[pid] = paper
        seen_titles[title_norm] = paper
        seen_fuzzy[fkey] = paper

    unique = list(seen_ids.values())
    return unique, removed


def normalize_arxiv_id(paper_id: str) -> str:
    return _normalize_paper_id(paper_id)
