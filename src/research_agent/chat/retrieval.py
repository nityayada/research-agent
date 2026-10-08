"""Retrieval for the research chat: chunk corpus, scoring, deterministic gates.

Chat retrieves ONLY from the selected papers of the completed run (stored
``paper_chunks`` + ``paper_insights``). Scoring reuses the pipeline's BM25 and
the shared MiniLM embedder, but the gates use *raw cosine* against the query:
the pipeline's min-max normalization always peaks at 1.0, which would make every
question look on-topic, so an absolute threshold is the only honest gate.

Two deterministic gates, both taken BEFORE any model is called:

1. **Paper gate** — query vs each selected paper's ``title + abstract``. Best
   cosine below ``CHAT_MIN_RETRIEVAL_SCORE`` → ``out_of_scope``.
2. **Chunk gate** — query vs every retrieved unit (chunk or abstract block).
   Best cosine below the same threshold → ``not_in_papers``.

Order matters: an off-topic question fails the paper gate first (``out_of_scope``)
even if a chunk score is coincidentally high; an on-topic question whose detail
isn't in the corpus fails the chunk gate (``not_in_papers``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from research_agent.config.settings import settings
from research_agent.models.schemas import ChatState, PaperMetadata

# Abstract-only blocks carry a synthetic id so an answer can cite them without
# ever pretending they are page-granular evidence.
ABSTRACT_PREFIX = "abstract:"


def _tokenize(text: str) -> list[str]:
    # Mirrors ranking/bm25_rank._tokenize exactly, so chat's BM25 corpus is
    # tokenized the same way the pipeline's is.
    return text.lower().split()


@dataclass
class CorpusUnit:
    """One retrievable evidence unit for chat.

    A stored ``paper_chunks`` row, or one synthetic ``abstract:<paper_id>``
    block for a selected paper with no full-text chunks.
    """

    chunk_id: str
    paper_id: str
    title: str
    section: str | None
    page: int | None
    text: str
    abstract_only: bool = False

    @property
    def is_abstract_block(self) -> bool:
        return self.abstract_only or self.chunk_id.startswith(ABSTRACT_PREFIX)


@dataclass
class RetrievalOutcome:
    """Everything the deterministic pass decided, plus what the model may see.

    ``state`` is None when both gates passed (a model call is allowed).
    """

    state: ChatState | None = None
    question: str = ""
    units: list[CorpusUnit] = field(default_factory=list)
    top_units: list[CorpusUnit] = field(default_factory=list)
    top_ids: list[str] = field(default_factory=list)
    best_topic_score: float = 0.0
    best_chunk_score: float = 0.0


def _norm(v: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(v)
    if denom == 0.0:
        return v
    return v / denom


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))  # both normalized


class ChatRetriever:
    """Scoring + gating for one question against one run's corpus.

    ``encoder`` is any object with ``encode(texts) -> list[list[float]]``; the
    default is the pipeline's shared MiniLM embedder. Tests inject a fake so
    the cosine gates are fully deterministic.
    """

    def __init__(self, encoder) -> None:
        self._encoder = encoder

    def retrieve(
        self,
        question: str,
        units: list[CorpusUnit],
        papers: list[PaperMetadata],
    ) -> RetrievalOutcome:
        outcome = RetrievalOutcome(question=question, units=units)
        if not units:
            return RetrievalOutcome(
                state=ChatState.NOT_IN_PAPERS,
                question=question,
                units=units,
            )

        texts: list[str] = [question]
        paper_pos: dict[str, int] = {}
        for paper in papers:
            paper_pos[paper.paper_id] = len(texts)
            texts.append((paper.title or "") + " " + (paper.abstract or ""))
        unit_pos: list[tuple[CorpusUnit, int]] = []
        for unit in units:
            unit_pos.append((unit, len(texts)))
            texts.append(unit.text)

        embeddings = [np.asarray(e, dtype=float) for e in self._encoder.encode(texts)]
        query = _norm(embeddings[0])

        outcome.best_topic_score = max(
            (_cosine(query, _norm(embeddings[i])) for i in paper_pos.values()), default=0.0
        )
        unit_scores = [
            (unit, _cosine(query, _norm(embeddings[i]))) for unit, i in unit_pos
        ]
        outcome.best_chunk_score = max((s for _, s in unit_scores), default=0.0)

        if outcome.best_topic_score < settings.CHAT_MIN_RETRIEVAL_SCORE:
            outcome.state = ChatState.OUT_OF_SCOPE
            return outcome
        if outcome.best_chunk_score < settings.CHAT_MIN_RETRIEVAL_SCORE:
            outcome.state = ChatState.NOT_IN_PAPERS
            return outcome

        outcome.top_units, outcome.top_ids = self._top_k(question, unit_scores)
        return outcome

    def _top_k(
        self,
        question: str,
        unit_scores: list[tuple[CorpusUnit, float]],
    ) -> tuple[list[CorpusUnit], list[str]]:
        """Order units by 0.5·(BM25 normalized) + 0.5·cosine and keep the top K.

        Gating already ran on raw cosine; this ordering only decides *which*
        evidence the model sees, so blending in lexical overlap is a refinement,
        not a gate.
        """
        corpus = [_tokenize(u.text) for u, _ in unit_scores]
        bm25 = BM25Okapi(corpus)
        bm25_scores = bm25.get_scores(_tokenize(question))
        if len(bm25_scores) > 0:
            min_s, max_s = (
                (float(bm25_scores.min()), float(bm25_scores.max()))
                if bm25_scores.any() and float(bm25_scores.max()) > float(bm25_scores.min())
                else (0.0, 0.0)
            )
            norm = (
                [(s - min_s) / (max_s - min_s) for s in bm25_scores.tolist()]
                if max_s > min_s
                else [0.5 for _ in unit_scores]
            )
        else:
            norm = [0.5 for _ in unit_scores]
        scored = sorted(
            ((u, 0.5 * cosine + 0.5 * n) for (u, cosine), n in zip(unit_scores, norm)),
            key=lambda pair: pair[1],
            reverse=True,
        )
        top = scored[: settings.CHAT_RETRIEVE_K]
        return [u for u, _ in top], [u.chunk_id for u, _ in top]