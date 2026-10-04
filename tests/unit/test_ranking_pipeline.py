"""Unit tests for ranking pipeline."""

import pytest

from research_agent.models.schemas import PaperInsight, PaperMetadata, PaperRole
from research_agent.ranking.pipeline import (
    annotate_selected_insights,
    annotate_selection,
    apply_relevance_floor,
    combine_scores,
    diversity_select,
    select_final_papers,
)


def make_scored(paper_id: str, relevance: float | None, canonical: bool = False):
    paper = PaperMetadata(paper_id=paper_id, title=f"Paper {paper_id}")
    paper.llm_relevance = relevance
    paper.is_canonical = canonical
    return paper


def test_floor_keeps_only_papers_near_the_best_relevance():
    # A broad topic: everything reasonably on-topic survives.
    kept, stats = apply_relevance_floor(
        [make_scored("1", 0.95), make_scored("2", 0.8), make_scored("3", 0.6)]
    )
    assert [p.paper_id for p in kept] == ["1", "2"]
    assert stats["candidates_passed"] == 2
    assert stats["candidates_filtered"] == 1


def test_floor_drops_irrelevant_papers_on_a_broad_topic():
    # best 0.95 -> bar 0.65, so a 0.2 paper (word overlap only) is dropped.
    kept, stats = apply_relevance_floor(
        [make_scored("1", 0.95), make_scored("2", 0.2)]
    )
    assert [p.paper_id for p in kept] == ["1"]
    assert stats["candidates_filtered"] == 1


def test_floor_uses_relative_bar_so_narrow_topics_still_work():
    # A narrow topic where nothing scores highly must still return its best
    # matches: a flat 0.4 minimum would wrongly return zero papers.
    kept, stats = apply_relevance_floor(
        [make_scored("1", 0.6), make_scored("2", 0.5), make_scored("3", 0.1)]
    )
    assert [p.paper_id for p in kept] == ["1", "2"]
    assert stats["relevance_floor"] == pytest.approx(0.4)


def test_floor_can_reject_everything_for_a_nonsense_query():
    # Nothing clears the hard minimum -> empty list, so the run fails honestly
    # instead of spending a parse budget on unrelated papers.
    kept, stats = apply_relevance_floor([make_scored("1", 0.3), make_scored("2", 0.1)])
    assert kept == []
    assert stats["candidates_passed"] == 0


def test_floor_survives_a_string_relevance_from_the_model():
    # Regression: the rerank schema declares relevance as a number, but a real
    # cached classification returned "0.72" as a string. Comparing it against a
    # float raised TypeError inside this function, rank_node swallowed it, and the
    # run reported "no relevant papers found" for 25 retrieved, scored papers.
    kept, stats = apply_relevance_floor(
        [make_scored("1", 0.95), make_scored("2", "0.72"), make_scored("3", 0.5)]
    )
    assert [p.paper_id for p in kept] == ["1", "2"]
    assert stats["candidates_filtered"] == 1
    assert stats["candidates_unjudged"] == 0


def test_floor_keeps_a_paper_whose_relevance_is_unusable():
    # A value that cannot be read as a score is "no verdict", not "zero". It must
    # be passed through unfiltered rather than dropped by the floor.
    kept, stats = apply_relevance_floor(
        [make_scored("1", 0.3), make_scored("2", "not a number"), make_scored("3", None)]
    )
    assert [p.paper_id for p in kept] == ["2", "3"]
    assert stats["candidates_unjudged"] == 2
    assert stats["candidates_passed"] == 2


def test_floor_never_filters_an_explicitly_requested_canonical_paper():
    kept, _ = apply_relevance_floor(
        [make_scored("1", 0.95), make_scored("2", 0.05, canonical=True)]
    )
    assert [p.paper_id for p in kept] == ["1", "2"]


def test_floor_passes_everything_through_when_there_are_no_verdicts():
    # No LLM relevance (quota exhausted / rerank skipped) must not silently
    # empty the pool — the caller reports the missing score instead.
    kept, stats = apply_relevance_floor([make_scored("1", None), make_scored("2", None)])
    assert [p.paper_id for p in kept] == ["1", "2"]
    assert stats["relevance_floor"] == 0.0


def test_floor_applied_before_top_up_so_lookalikes_cannot_fill_slots():
    # 5 is a maximum, not a quota: with 1 relevant paper, top-up must not
    # substitute 4 irrelevant ones to look thorough.
    relevant = [make_scored("1", 0.95)]
    junk = [make_scored(f"j{i}", 0.1) for i in range(6)]
    kept, _ = apply_relevance_floor([*relevant, *junk])
    selected = diversity_select(kept, n=5)
    assert [p.paper_id for p in selected] == ["1"]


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
    selected, selected_insights = select_final_papers([incomplete, complete], papers, final_count=1)
    assert selected[0].paper_id == "2"
    assert selected_insights[0].paper_id == "2"


def test_select_final_papers_empty():
    selected, selected_insights = select_final_papers([], {}, final_count=8)
    assert selected == []
    assert selected_insights == []


def test_diversity_select_records_reasons():
    papers = [
        PaperMetadata(paper_id="1", title="A", llm_role=PaperRole.FOUNDATIONAL),
        PaperMetadata(paper_id="2", title="B", llm_role=PaperRole.CORE_METHOD),
        PaperMetadata(paper_id="3", title="C", llm_role=PaperRole.FOUNDATIONAL),
    ]
    reasons: dict[str, str] = {}
    result = diversity_select(papers, n=2, reasons=reasons)
    assert len(result) == 2
    assert set(reasons.keys()) >= {p.paper_id for p in result}


def test_select_final_papers_records_diversity_reasons():
    papers = {
        str(i): PaperMetadata(paper_id=str(i), title=f"P{i}") for i in range(1, 8)
    }
    insights = [PaperInsight(paper_id=str(i), title=f"P{i}") for i in range(1, 8)]
    reasons: dict[str, str] = {}
    selected, _ = select_final_papers(insights, papers, final_count=5, diversity_reasons=reasons)
    assert len(selected) == 5
    for paper in selected:
        assert paper.paper_id in reasons


def test_annotate_selection_grounds_signals_and_primary():
    # No LLM opinions: signals come straight from the real rank values and the
    # dominant force decides the primary reason.
    papers = [
        PaperMetadata(
            paper_id="1",
            title="A",
            semantic_score=0.9,
            bm25_score=0.4,
            citation_count=5,
            published_date="2021-01-01",
        ),
        PaperMetadata(
            paper_id="2",
            title="B",
            semantic_score=0.2,
            bm25_score=0.8,
            citation_count=100,
            published_date="2021-01-01",
        ),
    ]
    annotate_selection(papers, reasons={"1": "rank_fill", "2": "diversity"})
    p1, p2 = papers
    assert p1.selection_signals.semantic_relevance == pytest.approx(0.9)
    assert p1.selection_signals.keyword_relevance == pytest.approx(0.4)
    assert p1.selection_signals.citation_relevance is not None
    assert p1.selection_signals.recency is None  # all papers share one year
    assert not p1.selection_signals.diversity
    assert p1.selection_reason.primary == "topic_relevance"
    assert "semantic 0.90" in (p2.selection_reason.topic_relevance or "") or (
        p2.selection_reason.topic_relevance is not None
    )
    # The diversity gate is the dominant force for p2 — primary reflects it.
    assert p2.selection_signals.diversity is True
    assert p2.selection_reason.primary == "diversity"


def test_annotate_selection_canonical_and_recency_forced():
    canonical = PaperMetadata(
        paper_id="old", title="Old", semantic_score=0.2, published_date="2018-06-01"
    )
    canonical.is_canonical = True
    recent = PaperMetadata(
        paper_id="new", title="New", semantic_score=0.1, published_date="2024-06-01"
    )
    annotate_selection([canonical, recent])
    # Canonical guarantee wins regardless of raw signals.
    assert canonical.selection_reason.primary == "canonical_milestone"
    # The non-canonical paper's dominance is recency (0.1 semantic vs 1.0 recency).
    assert recent.selection_reason.primary == "recent_development"
    assert recent.selection_signals.recency == pytest.approx(1.0)


def test_annotate_selected_insights_copies_reason():
    paper = PaperMetadata(paper_id="1", title="A", semantic_score=0.8)
    annotate_selection([paper], reasons={"1": "rank_fill"})
    insight = PaperInsight(paper_id="1", title="A")
    annotate_selected_insights([paper], [insight])
    assert insight.selection_reason is not None
    assert insight.selection_reason.primary == "topic_relevance"
    assert insight.selection_signals is not None
    assert insight.selection_signals.semantic_relevance == pytest.approx(0.8)
    assert insight.why_selected
