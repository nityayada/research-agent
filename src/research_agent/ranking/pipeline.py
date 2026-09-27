from __future__ import annotations

import math

from research_agent.config.settings import settings
from research_agent.models.schemas import (
    PaperAnalysisStatus,
    PaperInsight,
    PaperMetadata,
    PaperRole,
)


def _citation_normalized(papers: list[PaperMetadata]) -> dict[str, float]:
    """log1p-scaled, max-normalized citation signal (0 when no data)."""
    counts = [p.citation_count for p in papers if p.citation_count is not None]
    if not counts:
        return {}
    peak = max(counts)
    if peak <= 0:
        return {}
    return {
        p.paper_id: math.log1p(p.citation_count or 0) / math.log1p(peak)
        for p in papers
        if p.citation_count is not None
    }


def combine_scores(
    papers: list[PaperMetadata],
    bm25_weight: float | None = None,
    semantic_weight: float | None = None,
    citation_weight: float | None = None,
) -> list[PaperMetadata]:
    if bm25_weight is None:
        bm25_weight = settings.BM25_WEIGHT
    if semantic_weight is None:
        semantic_weight = settings.SEMANTIC_WEIGHT
    if citation_weight is None:
        citation_weight = settings.CITATION_WEIGHT

    citation_norm = _citation_normalized(papers)

    for paper in papers:
        bm25 = paper.bm25_score if paper.bm25_score is not None else 0.0
        semantic = paper.semantic_score if paper.semantic_score is not None else 0.0
        citation = citation_norm.get(paper.paper_id, 0.0)
        paper.combined_score = float(
            bm25 * bm25_weight + semantic * semantic_weight + citation * citation_weight
        )

    papers.sort(
        key=lambda p: p.combined_score if p.combined_score is not None else 0.0, reverse=True
    )
    return papers


def diversity_select(
    papers: list[PaperMetadata],
    n: int | None = None,
) -> list[PaperMetadata]:
    if n is None:
        n = settings.FINAL_PAPER_COUNT

    if len(papers) <= n:
        return papers

    selected: list[PaperMetadata] = []
    candidates = list(papers)

    role_priority = {
        PaperRole.FOUNDATIONAL: 0,
        PaperRole.CORE_METHOD: 1,
        PaperRole.MAJOR_IMPROVEMENT: 2,
        PaperRole.SURVEY: 3,
        PaperRole.EVALUATION: 4,
        PaperRole.APPLICATION: 5,
        PaperRole.RECENT_DIRECTION: 6,
    }

    candidates.sort(key=lambda p: role_priority.get(p.llm_role, 99))

    selected_themes: set[str] = set()

    for paper in candidates:
        if len(selected) >= n:
            break

        paper_theme = _infer_theme(paper)

        if paper_theme not in selected_themes or len(selected) < n // 2:
            selected.append(paper)
            selected_themes.add(paper_theme)

    # Theme-diversity gating can under-fill when many papers share one theme
    # (e.g. the whole parse pool is cs.CL). Top up with the remaining candidates
    # in ranked order so the final count is reached reliably.
    if len(selected) < n:
        for paper in papers:
            if len(selected) >= n:
                break
            if paper not in selected:
                selected.append(paper)

    return selected[:n]


def _infer_theme(paper: PaperMetadata) -> str:
    if paper.categories:
        return paper.categories[0]
    if paper.llm_role == PaperRole.FOUNDATIONAL:
        return "foundational"
    if paper.llm_role == PaperRole.CORE_METHOD:
        return "core_method"
    if paper.llm_role == PaperRole.MAJOR_IMPROVEMENT:
        return "improvement"
    if paper.llm_role == PaperRole.SURVEY:
        return "survey"
    if paper.llm_role == PaperRole.EVALUATION:
        return "evaluation"
    if paper.llm_role == PaperRole.APPLICATION:
        return "application"
    return "recent_direction"


def select_final_papers(
    insights: list[PaperInsight],
    papers_by_id: dict[str, PaperMetadata],
    final_count: int | None = None,
) -> tuple[list[PaperMetadata], list[PaperInsight]]:
    """Pick the best ``final_count`` papers from those that produced insights.

    Papers are ranked by insight completeness first (all five required fields
    present), then relevance, so rate-limited or truncated extractions never
    occupy a final slot when complete insights are available. Selected papers
    go through diversity-aware selection; ``(papers, insights)`` are returned
    aligned so downstream stages only see the final set.
    """
    if final_count is None:
        final_count = settings.FINAL_PAPER_COUNT

    by_id = {i.paper_id: i for i in insights}
    required = ("problem", "research_question", "key_idea", "method", "architecture")

    def _rank(insight: PaperInsight) -> tuple:
        status = insight.status
        status_value = status.value if isinstance(status, PaperAnalysisStatus) else status
        failed = status_value != PaperAnalysisStatus.ANALYSIS_COMPLETE.value
        abstract = (insight.source_scope or "full_text") != "full_text"
        incomplete = not all(bool(getattr(insight, field, "")) for field in required)
        return (failed, abstract, incomplete)

    pairs: list[tuple[tuple[bool, bool, bool], PaperInsight, PaperMetadata]] = []
    for insight in insights:
        paper = papers_by_id.get(insight.paper_id)
        if paper is None:
            continue
        pairs.append((_rank(insight), insight, paper))

    pairs.sort(
        key=lambda t: (
            t[0],
            -(t[2].combined_score if t[2].combined_score is not None else 0.0),
            -(t[2].llm_relevance if t[2].llm_relevance is not None else 0.0),
        ),
    )

    selected = diversity_select([p for _, _, p in pairs], n=final_count)
    selected_ids = {p.paper_id for p in selected}
    final_papers = [p for _, _, p in pairs if p.paper_id in selected_ids]
    final_insights = [by_id[p.paper_id] for p in final_papers]
    return final_papers, final_insights


async def rank_papers(
    papers: list[PaperMetadata],
    topic: str,
    top_n: int | None = None,
) -> list[PaperMetadata]:
    if not papers:
        return []

    if top_n is None:
        top_n = settings.FINAL_PAPER_COUNT

    from research_agent.ranking.bm25_rank import bm25_rank
    from research_agent.ranking.llm_rerank import llm_rerank
    from research_agent.ranking.semantic_ranker import get_embedder

    scored = await bm25_rank(papers, topic)

    embedder = get_embedder()
    scored = embedder.rank(scored, topic)

    scored = combine_scores(scored)

    reranked = await llm_rerank(scored, topic)

    final = diversity_select(reranked, n=top_n)

    return final
