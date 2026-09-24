from __future__ import annotations

from research_agent.config.settings import settings
from research_agent.models.schemas import PaperMetadata, PaperRole


def combine_scores(
    papers: list[PaperMetadata],
    bm25_weight: float | None = None,
    semantic_weight: float | None = None,
) -> list[PaperMetadata]:
    if bm25_weight is None:
        bm25_weight = settings.BM25_WEIGHT
    if semantic_weight is None:
        semantic_weight = settings.SEMANTIC_WEIGHT

    for paper in papers:
        bm25 = paper.bm25_score if paper.bm25_score is not None else 0.0
        semantic = paper.semantic_score if paper.semantic_score is not None else 0.0
        paper.combined_score = float(bm25 * bm25_weight + semantic * semantic_weight)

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


async def rank_papers(
    papers: list[PaperMetadata],
    topic: str,
    final_count: int | None = None,
) -> list[PaperMetadata]:
    if not papers:
        return []

    if final_count is None:
        final_count = settings.FINAL_PAPER_COUNT

    from research_agent.ranking.bm25_rank import bm25_rank
    from research_agent.ranking.llm_rerank import llm_rerank
    from research_agent.ranking.semantic_ranker import EmbeddingRanker

    scored = await bm25_rank(papers, topic)

    embedder = EmbeddingRanker()
    scored = embedder.rank(scored, topic)

    scored = combine_scores(scored)

    reranked = await llm_rerank(scored, topic)

    final = diversity_select(reranked, n=final_count)

    return final
