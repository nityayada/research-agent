"""Unit tests for ranking pipeline."""

import pytest

from research_agent.models.schemas import PaperMetadata, PaperRole
from research_agent.ranking.pipeline import combine_scores, diversity_select


def test_combine_scores():
    papers = [
        PaperMetadata(paper_id="1", title="A", bm25_score=0.5, semantic_score=0.8),
        PaperMetadata(paper_id="2", title="B", bm25_score=0.9, semantic_score=0.3),
    ]
    result = combine_scores(papers, bm25_weight=0.4, semantic_weight=0.6)
    # paper 1: 0.5*0.4 + 0.8*0.6 = 0.2+0.48 = 0.68
    # paper 2: 0.9*0.4 + 0.3*0.6 = 0.36+0.18 = 0.54
    assert result[0].paper_id == "1"
    assert result[0].combined_score == pytest.approx(0.5 * 0.4 + 0.8 * 0.6)


def test_diversity_select_less_than_n():
    papers = [
        PaperMetadata(paper_id="1", title="A"),
        PaperMetadata(paper_id="2", title="B"),
    ]
    result = diversity_select(papers, n=5)
    assert len(result) == 2


def test_diversity_select_by_role():
    papers = [
        PaperMetadata(paper_id="1", title="Foundational", llm_role=PaperRole.FOUNDATIONAL),
        PaperMetadata(paper_id="2", title="Improvement", llm_role=PaperRole.MAJOR_IMPROVEMENT),
        PaperMetadata(paper_id="3", title="Core", llm_role=PaperRole.CORE_METHOD),
        PaperMetadata(paper_id="4", title="Survey", llm_role=PaperRole.SURVEY),
        PaperMetadata(paper_id="5", title="App", llm_role=PaperRole.APPLICATION),
        PaperMetadata(paper_id="6", title="Eval", llm_role=PaperRole.EVALUATION),
        PaperMetadata(paper_id="7", title="Recent", llm_role=PaperRole.RECENT_DIRECTION),
    ]
    result = diversity_select(papers, n=7)
    assert len(result) == 7
    assert result[0].paper_id == "1"
    assert result[0].llm_role == PaperRole.FOUNDATIONAL


def test_diversity_select_limited():
    papers = [
        PaperMetadata(paper_id="1", title="A", llm_role=PaperRole.FOUNDATIONAL),
        PaperMetadata(paper_id="2", title="B", llm_role=PaperRole.CORE_METHOD),
        PaperMetadata(paper_id="3", title="C", llm_role=PaperRole.FOUNDATIONAL),
    ]
    result = diversity_select(papers, n=2)
    assert len(result) == 2
