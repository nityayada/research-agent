from __future__ import annotations

from sentence_transformers import SentenceTransformer

from research_agent.config.settings import settings
from research_agent.models.schemas import PaperMetadata
from research_agent.ranking.bm25_rank import normalize_scores
from research_agent.utils import timing


class EmbeddingRanker:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.EMBED_MODEL
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Weights load on first use, not at construction.

        ``rank`` returns early on an empty pool and ``model_name`` is often all
        a caller needs, yet the old eager load still pulled ~90MB of weights
        from the HF Hub -- so a unit test asserting a model name downloaded a
        model, and an unused ranker cost a real network round trip.
        """
        if self._model is None:
            # Split from encode() on purpose: the first call pays a one-off
            # ~90MB weight load that later calls never repeat, and a cold run
            # that looks slow in ranking is usually this line.
            with timing.stage("embed_load"):
                self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        with timing.stage("embed_compute"):
            embeddings = self.model.encode(
                texts, convert_to_numpy=True, normalize_embeddings=False
            )
        return [list(e) if hasattr(e, "__iter__") else e for e in embeddings]

    def rank(
        self,
        papers: list[PaperMetadata],
        topic: str,
        top_k: int | None = None,
    ) -> list[PaperMetadata]:
        if not papers:
            return []

        if top_k is None:
            top_k = settings.TOP_K_CANDIDATES

        texts = [topic] + [p.title + " " + p.abstract for p in papers]
        embeddings = self.encode(texts)

        topic_emb = embeddings[0]
        paper_embs = embeddings[1:]

        import numpy as np

        topic_np = np.array(topic_emb)
        scores: list[float] = []
        for emb in paper_embs:
            paper_np = np.array(emb)
            similarity = float(
                np.dot(topic_np, paper_np) / (np.linalg.norm(topic_np) * np.linalg.norm(paper_np))
            )
            scores.append(similarity)

        normalized = normalize_scores(scores)

        scored: list[tuple[PaperMetadata, float]] = list(zip(papers, normalized))
        scored.sort(key=lambda x: x[1], reverse=True)

        top = scored[:top_k]
        for paper, score in top:
            paper.semantic_score = float(score)

        return [p for p, _ in top]


_embedder_cache: EmbeddingRanker | None = None


def get_embedder() -> EmbeddingRanker:
    """Return a shared EmbeddingRanker, loaded once instead of per-run.

    SentenceTransformer loads model weights + (first time) downloads them from
    the HF Hub. Per-run construction made every research job pay that cost and
    stall; the singleton is built lazily inside a worker thread anyway, so the
    API event loop never blocks on it.
    """
    global _embedder_cache
    if _embedder_cache is None:
        _embedder_cache = EmbeddingRanker()
    return _embedder_cache
