"""Unit tests for ranking pipeline."""

import pytest

from research_agent.models.schemas import PaperInsight, PaperMetadata, PaperRole
from research_agent.ranking.pipeline import combine_scores, diversity_select, select_final_papers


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


def test_combine_scores_citation_ties_relevance():
    # Equal BM25+semantic relevance, but the cited paper must win once the
    # citation signal is blended in (W2626778328-style milestone).
    papers = [
        PaperMetadata(
            paper_id="1", title="Recent app", bm25_score=0.5, semantic_score=0.5, citation_count=4
        ),
        PaperMetadata(
            paper_id="2", title="Milestone", bm25_score=0.5, semantic_score=0.5, citation_count=6000
        ),
    ]
    result = combine_scores(papers, bm25_weight=0.4, semantic_weight=0.6, citation_weight=0.25)
    assert result[0].paper_id == "2"
    assert result[1].paper_id == "1"
    assert result[0].combined_score > result[1].combined_score


def test_combine_scores_citations_none_unchanged():
    papers = [
        PaperMetadata(paper_id="1", title="A", bm25_score=0.9, semantic_score=0.1),
        PaperMetadata(paper_id="2", title="B", bm25_score=0.1, semantic_score=0.9),
    ]
    result = combine_scores(papers, bm25_weight=0.5, semantic_weight=0.5, citation_weight=0.5)
    # No citation data => citation term is 0 for both, ordering by BM25+semantic.
    assert result[0].paper_id == "1"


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


def test_diversity_select_top_up_fills_remaining_when_themes_share():
    # All papers infer the same theme, so the diversity gate alone would
    # under-fill; the top-up pass must still reach n.
    papers = [PaperMetadata(paper_id=str(i), title=f"P{i}") for i in range(6)]
    result = diversity_select(papers, n=5)
    assert len(result) == 5


def _insight(paper_id: str, title: str) -> PaperInsight:
    return PaperInsight(paper_id=paper_id, title=title)


def test_select_final_papers_uses_only_insight_bearers():
    papers = {
        "1": PaperMetadata(paper_id="1", title="A", combined_score=0.9),
        "2": PaperMetadata(paper_id="2", title="B", combined_score=0.8),
        "3": PaperMetadata(paper_id="3", title="C", combined_score=0.7),
    }
    insights = [_insight("1", "A"), _insight("3", "C")]
    selected, selected_insights = select_final_papers(insights, papers, final_count=8)
    assert [p.paper_id for p in selected] == ["1", "3"]
    assert [i.paper_id for i in selected_insights] == ["1", "3"]


def test_select_final_papers_caps_at_final_count():
    papers = {str(i): PaperMetadata(paper_id=str(i), title=f"P{i}") for i in range(1, 21)}
    insights = [_insight(str(i), f"P{i}") for i in range(1, 21)]
    selected, selected_insights = select_final_papers(insights, papers, final_count=3)
    assert len(selected) == 3
    assert len(selected_insights) == 3


def test_select_final_papers_orders_by_score():
    papers = {
        "1": PaperMetadata(paper_id="1", title="Low", combined_score=0.2),
        "2": PaperMetadata(paper_id="2", title="High", combined_score=0.9),
    }
    insights = [_insight("1", "Low"), _insight("2", "High")]
    selected, _ = select_final_papers(insights, papers, final_count=8)
    assert selected[0].paper_id == "2"


def test_select_final_papers_prefers_complete_insights():
    # A complete (lower-scored) insight must beat an empty higher-scored one so
    # rate-limited extractions never occupy a final slot.
    papers = {
        "1": PaperMetadata(paper_id="1", title="Empty high", combined_score=0.9),
        "2": PaperMetadata(paper_id="2", title="Complete low", combined_score=0.5),
    }
    complete = PaperInsight(
        paper_id="2",
        title="Complete low",
        problem="p",
        research_question="q",
        key_idea="i",
        method="m",
        architecture="a",
    )
    incomplete = _insight("1", "Empty high")
    selected, selected_insights = select_final_papers(
        [incomplete, complete], papers, final_count=1
    )
    assert selected[0].paper_id == "2"
    assert selected_insights[0].paper_id == "2"


def test_select_final_papers_empty():
    selected, selected_insights = select_final_papers([], {}, final_count=8)
    assert selected == []
    assert selected_insights == []
