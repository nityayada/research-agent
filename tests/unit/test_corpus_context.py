"""Unit tests for CorpusContext and mode-dependent caps (Phase 3).

The gap this closes: the caps were global constants read directly inside the
nodes, and the landscape prompt was handed a bare topic string. So one run's
corpus size was invisible to the stage that describes it, and a cap at or above
the parse pool would report a count the run never reached.
"""

import pytest

from research_agent.config.settings import settings
from research_agent.models.schemas import (
    CorpusContext,
    CorpusPaper,
    CorpusTier,
    LandscapeMode,
    PaperInsight,
    PaperMetadata,
)
from research_agent.ranking.pipeline import (
    build_corpus_context,
    corpus_tier,
    is_usable_insight,
    resolve_corpus_limits,
)


def _paper(pid: str, *, canonical: bool = False, date: str | None = "2024-01-15"):
    return PaperMetadata(
        paper_id=pid,
        title=f"Paper {pid}",
        authors=["A"],
        abstract="abs",
        published_date=date,
        is_canonical=canonical,
    )


def _insight(pid: str, *, areas: list[str] | None = None, year: int | None = None):
    return PaperInsight(
        paper_id=pid,
        title=f"Paper {pid}",
        year=year,
        problem="p",
        research_question="q",
        key_idea="k",
        method="m",
        architecture="a",
        research_area=areas or [],
    )


# --------------------------------------------------------------------------
# Caps
# --------------------------------------------------------------------------


def test_pool_stays_above_the_final_count():
    """The pool is a superset that exists so failures cannot shrink the result.
    If it ever drops to or below the final count the cap becomes a no-op and the
    run reports a number it did not reach."""
    assert settings.PARSE_POOL_COUNT > settings.FINAL_PAPER_COUNT


def test_resolve_corpus_limits_is_mode_dependent():
    quick_pool, quick_final = resolve_corpus_limits("field")
    std_pool, std_final = resolve_corpus_limits("field", profile="standard")
    paper_pool, paper_final = resolve_corpus_limits("paper")
    # Phase-3 default is "quick": 7 parsed to find 5 final.
    assert (quick_pool, quick_final) == (
        settings.QUICK_PARSE_POOL_COUNT,
        settings.QUICK_FINAL_PAPER_COUNT,
    )
    # The pre-Phase-3 8/12 size is opt-in, not the default.
    assert (std_pool, std_final) == (settings.PARSE_POOL_COUNT, settings.FINAL_PAPER_COUNT)
    assert (paper_pool, paper_final) == (1, 1)
    # A single named paper cannot be outnumbered by its own pool.
    assert paper_final == 1


def test_quick_pool_stays_above_its_final_count():
    """The Phase-3 quick pool is still a superset: failures cannot shrink the
    result below the final count."""
    quick_pool, quick_final = resolve_corpus_limits("field", profile="quick")
    assert quick_pool > quick_final


def test_unknown_mode_falls_back_to_the_field_corpus_not_to_one_paper():
    """Defaulting an unrecognized mode to the small corpus would silently turn a
    field run into a single-paper answer."""
    assert resolve_corpus_limits(None) == resolve_corpus_limits("field")
    assert resolve_corpus_limits("") == resolve_corpus_limits("field")


# --------------------------------------------------------------------------
# Tier
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "tier"),
    [
        (0, CorpusTier.SOLE_SOURCE),
        (1, CorpusTier.SOLE_SOURCE),
        (2, CorpusTier.THIN),
        (3, CorpusTier.THIN),
        (4, CorpusTier.SYNTHESIZABLE),
        (12, CorpusTier.SYNTHESIZABLE),
    ],
)
def test_corpus_tier_thresholds(size, tier):
    assert corpus_tier(size) is tier


def test_one_paper_cannot_support_synthesis():
    """With a single source nothing can be corroborated, so claim validation has
    to be able to ask this rather than assume a multi-paper corpus."""
    single = CorpusContext(mode=LandscapeMode.SINGLE_PAPER, tier=CorpusTier.SOLE_SOURCE, corpus_size=1)
    assert single.supports_synthesis() is False
    thin = CorpusContext(mode=LandscapeMode.TOPIC, tier=CorpusTier.THIN, corpus_size=2)
    assert thin.supports_synthesis() is True


# --------------------------------------------------------------------------
# Scope statement: required in both modes, never a completeness claim
# --------------------------------------------------------------------------


def test_single_paper_scope_names_the_paper():
    ctx = CorpusContext(
        mode=LandscapeMode.SINGLE_PAPER,
        tier=CorpusTier.SOLE_SOURCE,
        corpus_size=1,
        papers=[CorpusPaper(paper_id="p1", title="Attention Is All You Need")],
    )
    text = ctx.scope_statement()
    assert "single paper" in text
    assert "Attention Is All You Need" in text


def test_topic_scope_states_the_sample_size_and_disclaims_completeness():
    """A retrieved sample must never read as the field, whatever the model says
    next. This sentence is the structural guard, so it is asserted directly."""
    ctx = CorpusContext(
        mode=LandscapeMode.TOPIC,
        tier=CorpusTier.SYNTHESIZABLE,
        corpus_size=4,
        covered_areas=["NLP", "vision"],
    )
    text = ctx.scope_statement()
    assert "4 retrieved papers" in text
    assert "not an exhaustive survey" in text
    assert "covering NLP, vision" in text


def test_topic_scope_survives_an_empty_corpus():
    """A run that produced nothing still has to produce a sentence."""
    ctx = CorpusContext(mode=LandscapeMode.TOPIC, tier=CorpusTier.SOLE_SOURCE, corpus_size=0)
    text = ctx.scope_statement()
    assert "0 retrieved papers" in text
    assert "not an exhaustive survey" in text


def test_scope_statement_is_pluralization_correct():
    one = CorpusContext(mode=LandscapeMode.TOPIC, tier=CorpusTier.SOLE_SOURCE, corpus_size=1)
    assert "1 retrieved paper." in one.scope_statement()
    assert "1 retrieved papers" not in one.scope_statement()


# --------------------------------------------------------------------------
# Building the context from the real final set
# --------------------------------------------------------------------------


def test_context_counts_only_papers_with_usable_insights():
    """A failed or abstract-only extraction is an honest placeholder, not
    evidence. Counting it would let the tier claim synthesis support that the
    corpus cannot actually provide."""
    papers = [_paper("1"), _paper("2"), _paper("3")]
    insights = [_insight("1"), _insight("2")]
    ctx = build_corpus_context("field", papers, insights)
    assert ctx.corpus_size == 2
    assert ctx.ids() == ["1", "2"]
    assert ctx.tier is CorpusTier.THIN


def test_context_ignores_insights_with_no_matching_paper():
    """An insight for a paper that never made the pool must not inflate the
    corpus, or the count would exceed the papers on screen."""
    ctx = build_corpus_context("field", [_paper("1")], [_insight("1"), _insight("ghost")])
    assert ctx.corpus_size == 1
    assert ctx.ids() == ["1"]


def test_context_collects_areas_from_insights():
    papers = [_paper("1"), _paper("2")]
    insights = [
        _insight("1", areas=["NLP"]),
        _insight("2", areas=["NLP", "vision"]),
    ]
    ctx = build_corpus_context("field", papers, insights)
    # deduped, first-seen order
    assert ctx.covered_areas == ["NLP", "vision"]


def test_context_carries_years_for_temporal_relationships():
    """Relationships need a 'since' year, and papers often only have a date
    string, so the year is coerced rather than left None."""
    papers = [_paper("1", date="2017-06-12"), _paper("2", date="2023-01-02")]
    ctx = build_corpus_context("field", papers, [_insight("1"), _insight("2")])
    assert [p.year for p in ctx.papers] == [2017, 2023]


def test_insight_year_wins_over_the_paper_date():
    papers = [_paper("1", date="2017-06-12")]
    ctx = build_corpus_context("field", papers, [_insight("1", year=2018)])
    assert ctx.papers[0].year == 2018


def test_context_falls_back_to_paper_id_when_title_is_missing():
    ctx = build_corpus_context(
        "field", [PaperMetadata(paper_id="1", title="", authors=[], abstract="a")], [_insight("1")]
    )
    assert ctx.papers[0].title == "1"


def test_paper_mode_context_is_a_sole_source():
    """The tier is derived from the corpus, not from the mode string, so a
    paper-mode run can never be talked into field-level claims."""
    ctx = build_corpus_context("paper", [_paper("1"), _paper("2")], [_insight("1")])
    assert ctx.mode is LandscapeMode.SINGLE_PAPER
    assert ctx.tier is CorpusTier.SOLE_SOURCE
    assert ctx.supports_synthesis() is False


def test_context_records_what_the_run_asked_for():
    """final_target and the real corpus_size are both kept, so the UI can say
    '6 of 5' instead of implying the cap was met."""
    papers = [_paper(str(i)) for i in range(5)]
    insights = [_insight(str(i)) for i in range(5)]
    ctx = build_corpus_context("field", papers, insights, parse_pool_size=12)
    _, final_default = resolve_corpus_limits("field")
    assert ctx.final_target == final_default
    assert ctx.parse_pool_size == 12
    assert ctx.corpus_size == 5


def test_is_usable_insight_rejects_abstract_only():
    from research_agent.models.schemas import PaperAnalysisStatus

    placeholder = _insight("1")
    placeholder.status = PaperAnalysisStatus.ANALYSIS_COMPLETE
    placeholder.source_scope = "abstract_only"
    assert is_usable_insight(placeholder) is False
    assert is_usable_insight(_insight("1")) is True


# --------------------------------------------------------------------------
# select_node must actually publish it
# --------------------------------------------------------------------------


def _insight_for(paper: PaperMetadata) -> PaperInsight:
    insight = _insight(paper.paper_id)
    insight.year = None
    return insight


@pytest.mark.asyncio
async def test_select_node_publishes_a_corpus_matching_the_final_set():
    """The whole point is that the landscape stage reads the same corpus the
    user sees. If the context were built before the canonical backfill and cap
    eviction, its count would disagree with selected_papers."""
    from research_agent.workflows import nodes
    from research_agent.workflows.state import initial_state

    papers = [_paper(str(i), date=f"20{20 + i:02d}-01-01") for i in range(4)]
    state = {
        **initial_state("Transformers", run_mode="field"),
        "selected_papers": papers,
        "paper_insights": [_insight_for(p) for p in papers],
    }
    out = await nodes.select_node(state)

    corpus = out["corpus_context"]
    assert corpus is not None
    assert corpus.corpus_size == len(out["selected_papers"])
    assert corpus.ids() == [p.paper_id for p in out["selected_papers"]]
    assert corpus.mode is LandscapeMode.TOPIC
    # 4 papers crosses into synthesizable (thin is 2-3)
    assert corpus.tier is CorpusTier.SYNTHESIZABLE
    assert [p.year for p in corpus.papers] == [2020, 2021, 2022, 2023]
    # and the run reports it, so a shortfall is visible instead of silent
    assert out["run_metadata"]["corpus_size"] == corpus.corpus_size
    assert out["run_metadata"]["corpus_tier"] == "synthesizable"
    assert out["run_metadata"]["corpus_mode"] == "topic"


@pytest.mark.asyncio
async def test_select_node_publishes_a_sole_source_in_paper_mode():
    from research_agent.workflows import nodes
    from research_agent.workflows.state import initial_state

    papers = [_paper("1"), _paper("2")]
    state = {
        **initial_state("Attention Is All You Need", run_mode="paper"),
        "selected_papers": papers,
        "paper_insights": [_insight_for(p) for p in papers],
    }
    out = await nodes.select_node(state)

    corpus = out["corpus_context"]
    assert corpus.mode is LandscapeMode.SINGLE_PAPER
    # capped at 1 by the mode, whatever the pool held
    assert corpus.corpus_size == 1
    assert corpus.tier is CorpusTier.SOLE_SOURCE
    assert corpus.supports_synthesis() is False
