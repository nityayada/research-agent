from __future__ import annotations

from rank_bm25 import BM25Okapi

from research_agent.config.settings import settings
from research_agent.models.schemas import PaperMetadata


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    min_s = min(scores)
    max_s = max(scores)
    if max_s == min_s:
        return [0.5 for _ in scores]
    return [(s - min_s) / (max_s - min_s) for s in scores]


async def bm25_rank(
    papers: list[PaperMetadata], topic: str, top_k: int | None = None
) -> list[PaperMetadata]:
    if not papers:
        return []

    if top_k is None:
        top_k = settings.TOP_K_CANDIDATES

    corpus = [_tokenize(p.title + " " + p.abstract) for p in papers]
    bm25 = BM25Okapi(corpus)
    query_tokens = _tokenize(topic)

    scored: list[tuple[PaperMetadata, float]] = []
    for i, paper in enumerate(papers):
        score = bm25.get_scores(query_tokens)[i]
        paper.bm25_score = float(score)
        scored.append((paper, score))

    scored.sort(key=lambda x: x[1], reverse=True)

    return [p for p, _ in scored[:top_k]]
