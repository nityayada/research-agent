"""Unit tests for BM25 ranking."""

import pytest

from research_agent.models.schemas import PaperMetadata
from research_agent.ranking.bm25_rank import _tokenize, bm25_rank, normalize_scores


def test_tokenize():
    result = _tokenize("Hello World Hello")
    assert result == ["hello", "world", "hello"]


def test_normalize_scores():
    scores = [0.0, 0.5, 1.0]
    result = normalize_scores(scores)
    assert result == [0.0, 0.5, 1.0]


def test_normalize_scores_uniform():
    scores = [0.5, 0.5, 0.5]
    result = normalize_scores(scores)
    assert result == [0.5, 0.5, 0.5]


def test_normalize_scores_empty():
    assert normalize_scores([]) == []


@pytest.mark.asyncio
async def test_bm25_rank():
    papers = [
        PaperMetadata(
            paper_id="1",
            title="RAG paper",
            authors=["A"],
            abstract="retrieval augmented generation",
        ),
        PaperMetadata(paper_id="2", title="Other paper", authors=["B"], abstract="something else"),
    ]
    ranked = await bm25_rank(papers, topic="RAG")
    assert len(ranked) == 2
    assert ranked[0].paper_id == "1"
    assert papers[0].bm25_score is not None


@pytest.mark.asyncio
async def test_bm25_rank_top_k():
    papers = [
        PaperMetadata(
            paper_id="1",
            title="RAG paper",
            authors=["A"],
            abstract="retrieval augmented generation",
        ),
        PaperMetadata(paper_id="2", title="Other paper", authors=["B"], abstract="something else"),
        PaperMetadata(
            paper_id="3", title="RAG again", authors=["C"], abstract="retrieval augmented"
        ),
    ]
    ranked = await bm25_rank(papers, topic="RAG", top_k=2)
    assert len(ranked) == 2
