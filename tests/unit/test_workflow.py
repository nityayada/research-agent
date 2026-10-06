"""Unit tests for the LangGraph research workflow (all external calls mocked)."""

from unittest.mock import AsyncMock, patch

import pytest

from research_agent.models.schemas import (
    PaperAnalysisStatus,
    PaperInsight,
    PaperMetadata,
    PaperRole,
    ReadingStep,
    Relationship,
    ResearchTheme,
)
from research_agent.workflows import nodes
from research_agent.workflows.graph import build_graph, run_research
from research_agent.workflows.state import initial_state


@pytest.fixture(autouse=True)
def _isolated_analysis_store(tmp_path, monkeypatch):
    """extract_node persists analyses to SQLite: point it at a temp DB so
    tests exercise the real path without touching repo data."""
    from research_agent.config.settings import settings
    from research_agent.storage import db as store

    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    store.init_db()


def make_paper(paper_id: str = "1") -> PaperMetadata:
    return PaperMetadata(
        paper_id=paper_id,
        title=f"Paper {paper_id}",
        authors=["Author A"],
        abstract="abstract",
        pdf_url="https://arxiv.org/pdf/2401.12345.pdf",
    )


def _rank_returning(pool: list[PaperMetadata], floor_stats: dict):
    """A rank_papers stand-in that reports a floor outcome and returns a pool."""

    async def _rank(candidates, topic, top_n=None, stats=None):
        if stats is not None:
            stats.update(floor_stats)
        return list(pool)

    return _rank


def make_insight(paper_id: str = "1") -> PaperInsight:
    return PaperInsight(
        paper_id=paper_id,
        title=f"Paper {paper_id}",
        year=2024,
        problem="p",
        research_question="q",
        key_idea="idea",
        method="m",
        architecture="a",
        paper_role=PaperRole.CORE_METHOD,
    )


@pytest.mark.asyncio
async def test_expand_queries_node():
    with patch.object(
        nodes,
        "expand_queries",
        AsyncMock(
            return_value={
                "queries": ["q1", "q2"],
                "canonical_titles": ["Attention Is All You Need"],
            }
        ),
    ):
        out = await nodes.expand_queries_node(initial_state("RAG"))
    # The exact topic is always prepended; duplicates collapsed.
    assert out["expanded_queries"] == ["RAG", "q1", "q2"]
    assert out["canonical_titles"] == ["Attention Is All You Need"]
    assert out["errors"] == []


@pytest.mark.asyncio
async def test_expand_queries_node_falls_back_to_topic():
    with patch.object(nodes, "expand_queries", AsyncMock(side_effect=RuntimeError("llm down"))):
        out = await nodes.expand_queries_node(initial_state("RAG"))
    assert out["expanded_queries"] == ["RAG"]
    assert out["canonical_titles"] == []
    assert any("expand_queries" in e for e in out["errors"])


@pytest.mark.asyncio
async def test_discover_node():
    papers = [make_paper("1"), make_paper("2")]
    with (
        patch.object(
            nodes,
            "search_many",
            AsyncMock(return_value={"papers": papers, "raw_count": 2, "errors": []}),
        ),
        patch.object(nodes, "deduplicate", return_value=(papers, 0)),
    ):
        out = await nodes.discover_node({**initial_state("RAG"), "expanded_queries": ["q1"]})
    assert out["candidate_papers"] == papers
    assert out["run_metadata"]["candidate_count"] == 2
    assert not any(p.is_canonical for p in out["candidate_papers"])


@pytest.mark.asyncio
async def test_discover_node_marks_canonical_hits():
    base = [make_paper("1")]
    canonical = [make_paper("1706.03762")]
    canonical[0].title = "Attention Is All You Need"
    with (
        patch.object(
            nodes,
            "search_many",
            AsyncMock(
                side_effect=[
                    {"papers": base, "raw_count": 1, "errors": []},
                    {"papers": canonical, "raw_count": 1, "errors": []},
                ]
            ),
        ),
        patch.object(nodes, "deduplicate", return_value=(base + canonical, 0)),
    ):
        out = await nodes.discover_node(
            {
                **initial_state("Transformer"),
                "expanded_queries": ["q1"],
                "canonical_titles": ["Attention Is All You Need"],
            }
        )
    assert [p.paper_id for p in out["candidate_papers"]] == ["1", "1706.03762"]
    canonical_hit = next(p for p in out["candidate_papers"] if p.paper_id == "1706.03762")
    assert canonical_hit.is_canonical is True
    assert out["run_metadata"]["canonical_count"] == 1


@pytest.mark.asyncio
async def test_discover_node_exact_title_marks_only_true_canonical():
    # arXiv ti: is a substring match, so "Attention Is All You Need" also
    # returns the 2021 "Attention is All You Need? Good Embeddings..." paper.
    # Only the exact title must be flagged canonical.
    exact = make_paper("1706.03762")
    exact.title = "Attention Is All You Need"
    impostor = make_paper("2106.16130")
    impostor.title = "Attention is All You Need? Good Embeddings with Attention for Tabular Data"
    impostor.citation_count = 3
    with (
        patch.object(
            nodes,
            "search_many",
            AsyncMock(return_value={"papers": [], "raw_count": 0, "errors": []}),
        ),
        patch.object(
            nodes,
            "deduplicate",
            return_value=([exact, impostor], 0),
        ),
    ):
        # Second search_many call (canonical query) returns both papers; base
        # search returns the impostor too. Assert only the exact title is marked.
        out = await nodes.discover_node(
            {
                **initial_state("Transformer"),
                "expanded_queries": ["transformer"],
                "canonical_titles": ["Attention Is All You Need"],
            }
        )
    by_id = {p.paper_id: p for p in out["candidate_papers"]}
    assert by_id["1706.03762"].is_canonical is True
    assert by_id["2106.16130"].is_canonical is False
    assert out["run_metadata"]["canonical_count"] == 1


@pytest.mark.asyncio
async def test_citations_node():
    papers = [make_paper("1706.03762")]
    with patch.object(nodes, "enrich_citations", AsyncMock(return_value={"1706.03762": 76800})):
        out = await nodes.citations_node(
            {**initial_state("Transformer"), "candidate_papers": papers}
        )
    assert out["candidate_papers"][0].citation_count == 76800
    assert out["run_metadata"]["cited_count"] == 1


@pytest.mark.asyncio
async def test_rank_node():
    papers = [make_paper("1")]
    with patch.object(nodes, "rank_papers", AsyncMock(return_value=papers)):
        out = await nodes.rank_node({**initial_state("RAG"), "candidate_papers": papers})
    assert out["selected_papers"] == papers
    assert out["run_metadata"]["selected_count"] == 1


@pytest.mark.asyncio
async def test_rank_node_reports_no_relevant_papers_when_every_score_was_too_low():
    # Valid verdicts, all below the bar: refusing is the honest answer, and the
    # run must say so rather than spend a parse budget on unrelated papers.
    candidates = [make_paper("1"), make_paper("2")]
    outcome = {
        "relevance_floor": 0.4,
        "candidates_passed": 0,
        "candidates_filtered": 2,
        "candidates_unjudged": 0,
    }
    with patch.object(nodes, "rank_papers", AsyncMock(side_effect=_rank_returning([], outcome))):
        out = await nodes.rank_node(
            {**initial_state("Transformer"), "candidate_papers": candidates}
        )

    assert out["selected_papers"] == []
    assert out["run_metadata"].get("no_relevant_papers") is True
    assert out["run_metadata"].get("relevance_scoring_degraded") is None
    assert any("no candidate cleared the relevance bar" in e for e in out["errors"])


@pytest.mark.asyncio
async def test_rank_node_does_not_claim_irrelevance_when_scoring_produced_nothing():
    # An empty pool where nothing was actually filtered means scoring/selection
    # broke, not that arXiv had no relevant papers. That distinction is the whole
    # point: a crash used to be reported to the user as a relevance verdict.
    candidates = [make_paper("1"), make_paper("2")]
    outcome = {
        "relevance_floor": 0.0,
        "candidates_passed": 2,
        "candidates_filtered": 0,
        "candidates_unjudged": 2,
    }
    with patch.object(nodes, "rank_papers", AsyncMock(side_effect=_rank_returning([], outcome))):
        out = await nodes.rank_node(
            {**initial_state("Transformer"), "candidate_papers": candidates}
        )

    # falls back to the retrieval order rather than returning nothing
    assert [p.paper_id for p in out["selected_papers"]] == ["1", "2"]
    assert "no_relevant_papers" not in out["run_metadata"]
    assert out["run_metadata"].get("relevance_scoring_degraded") is True
    assert any("no usable verdict" in e for e in out["errors"])
    assert not any("no candidate cleared" in e for e in out["errors"])


@pytest.mark.asyncio
async def test_rank_node_guarantees_canonical_into_pool():
    # Even if keyword ranking dropped the canonical paper, it must get a slot.
    pool = [make_paper("1")]
    candidates = [make_paper("1"), make_paper("1706.03762")]
    candidates[1].is_canonical = True
    with patch.object(nodes, "rank_papers", AsyncMock(return_value=pool)):
        out = await nodes.rank_node(
            {**initial_state("Transformer"), "candidate_papers": candidates}
        )
    paper_ids = [p.paper_id for p in out["selected_papers"]]
    assert "1706.03762" in paper_ids
    assert out["run_metadata"]["parse_pool"] == 2


@pytest.mark.asyncio
async def test_rank_node_pool_never_exceeds_parse_pool():
    # Canonical guarantee must evict, not grow: pool stays at the effective
    # profile's parse pool (quick by default -> 7).
    from research_agent.ranking.pipeline import resolve_corpus_limits

    cap, _ = resolve_corpus_limits("field")
    pool = [make_paper(str(i)) for i in range(cap)]
    canonical = make_paper("1706.03762")
    canonical.is_canonical = True
    with patch.object(nodes, "rank_papers", AsyncMock(return_value=pool)):
        out = await nodes.rank_node(
            {**initial_state("Transformer"), "candidate_papers": [*pool, canonical]}
        )
    selected = out["selected_papers"]
    assert len(selected) == cap
    assert "1706.03762" in [p.paper_id for p in selected]
    assert out["run_metadata"]["parse_pool"] == cap


@pytest.mark.asyncio
async def test_select_node_never_exceeds_final_count():
    # cap complete papers + 1 canonical with no insight: canonical gets its
    # guaranteed slot by evicting the lowest-ranked paper, total stays at the
    # cap. Built from `cap` rather than a literal so the invariant is tested,
    # not the current number. Default profile is quick, so the cap is the
    # quick final count, not the old 8-paper standard.
    from research_agent.ranking.pipeline import resolve_corpus_limits

    _, cap = resolve_corpus_limits("field")
    scores = [0.9 - 0.01 * i for i in range(cap)]
    normals = []
    for i, score in enumerate(scores):
        p = make_paper(str(i))
        p.combined_score = score
        normals.append(p)
    evicted_id = normals[-1].paper_id
    canonical = make_paper("1706.03762")
    canonical.title = "Attention Is All You Need"
    canonical.is_canonical = True
    canonical.citation_count = 100000
    insights = [make_insight(str(i)) for i in range(cap)]

    state = {
        **initial_state("Transformer"),
        "selected_papers": [*normals, canonical],
        "paper_insights": insights,
    }
    out = await nodes.select_node(state)
    selected_ids = [p.paper_id for p in out["selected_papers"]]
    assert len(selected_ids) == cap
    assert "1706.03762" in selected_ids
    assert evicted_id not in selected_ids  # lowest score evicted
    insight_ids = [i.paper_id for i in out["paper_insights"]]
    assert sorted(insight_ids) == sorted(selected_ids)  # still aligned
    assert out["run_metadata"]["selected_count"] == cap


@pytest.mark.asyncio
async def test_select_node_repersists_annotated_insights_to_db():
    # Selection reasons are annotated only after extraction, so select_node
    # must re-save the final insights: the DB row is the single source of
    # truth and must carry why_selected + selection_reason_json.
    from research_agent.storage import db as store

    paper = make_paper("1706.03762")
    paper.title = "Attention Is All You Need"
    paper.is_canonical = True
    paper.citation_count = 100000
    insight = make_insight("1706.03762")
    insight.status = PaperAnalysisStatus.ANALYSIS_COMPLETE
    state = {
        **initial_state("Transformer"),
        "selected_papers": [paper],
        "paper_insights": [insight],
    }
    out = await nodes.select_node(state)
    annotated = out["paper_insights"][0]
    assert annotated.why_selected
    with store.session_scope() as session:
        row = (
            session.query(store.PaperInsightModel)
            .filter_by(paper_id="1706.03762")
            .one()
        )
        assert row.why_selected == annotated.why_selected
        assert row.selection_reason_json
        assert row.selection_signals_json


@pytest.mark.asyncio
async def test_select_node_resave_does_not_count_as_retry():
    # The post-selection re-save is an amendment, not a new analysis attempt:
    # retry_count must keep counting attempts only.
    from research_agent.storage import db as store

    paper = make_paper("1")
    paper.combined_score = 0.9
    insight = make_insight("1")
    insight.status = PaperAnalysisStatus.ANALYSIS_COMPLETE
    nodes._persist_analysis(insight)
    state = {
        **initial_state("Transformer"),
        "selected_papers": [paper],
        "paper_insights": [insight],
    }
    await nodes.select_node(state)
    with store.session_scope() as session:
        row = session.query(store.PaperModel).filter_by(paper_id="1").one()
        assert row.retry_count == 1


@pytest.mark.asyncio
async def test_select_node_guarantees_canonical_with_placeholder():
    # A canonical paper that failed to parse (no insight at all) must still
    # land a final slot — as a failed-status record with a labelled abstract
    # fallback, never with invented content.
    normal = make_paper("1")
    normal.combined_score = 0.9
    canonical = make_paper("1706.03762")
    canonical.title = "Attention Is All You Need"
    canonical.is_canonical = True
    canonical.citation_count = 100000
    normal_insight = make_insight("1")

    state = {
        **initial_state("Transformer"),
        "selected_papers": [normal, canonical],
        "paper_insights": [normal_insight],
    }
    out = await nodes.select_node(state)
    selected_ids = [p.paper_id for p in out["selected_papers"]]
    assert selected_ids == ["1706.03762", "1"]  # canonical first
    insight_by_id = {i.paper_id: i for i in out["paper_insights"]}
    placeholder = insight_by_id["1706.03762"]
    assert placeholder.status == PaperAnalysisStatus.ANALYSIS_FAILED
    assert placeholder.is_metadata_only is True
    assert placeholder.problem  # abstract-derived summary
    assert "guaranteed a slot" not in (placeholder.key_idea or "")  # nothing invented
    assert any("canonical paper" in e for e in out["errors"])


@pytest.mark.asyncio
async def test_select_node_upgrades_rate_limited_canonical_insight():
    # A canonical paper already selected but with an empty (rate-limited)
    # insight gets upgraded to the metadata placeholder.
    canonical = make_paper("canon")
    canonical.is_canonical = True
    canonical.abstract = "We introduce the core approach."
    stub = make_insight("canon")
    stub.problem = stub.research_question = stub.key_idea = stub.method = stub.architecture = ""

    state = {
        **initial_state("Transformer"),
        "selected_papers": [canonical],
        "paper_insights": [stub],
    }
    out = await nodes.select_node(state)
    [upgraded] = out["paper_insights"]
    assert upgraded.problem  # replaced with the placeholder's summary
    assert upgraded.is_metadata_only is True


@pytest.mark.asyncio
async def test_select_node_grounds_selection_reason_from_real_ranks():
    # why_selected must come from the actual scoring, never the LLM: the
    # top-semantic paper reports topic_relevance with its measured signals.
    papers = [make_paper("1"), make_paper("2"), make_paper("3")]
    for pid, semantic, bm25 in (("1", 0.9, 0.4), ("2", 0.5, 0.6), ("3", 0.3, 0.3)):
        paper = next(p for p in papers if p.paper_id == pid)
        paper.semantic_score = semantic
        paper.bm25_score = bm25
    insights = [make_insight(str(i)) for i in (1, 2, 3)]
    state = {
        **initial_state("Transformer"),
        "selected_papers": papers,
        "paper_insights": insights,
    }
    out = await nodes.select_node(state)
    by_id = {i.paper_id: i for i in out["paper_insights"]}
    top = by_id["1"]
    assert top.selection_reason is not None
    assert top.selection_reason.primary == "topic_relevance"
    assert top.selection_signals is not None
    assert top.selection_signals.semantic_relevance == pytest.approx(0.9)
    assert top.selection_signals.keyword_relevance == pytest.approx(0.4)
    assert top.selection_signals.citation_relevance is None
    assert top.why_selected
    for paper in out["selected_papers"]:
        assert paper.selection_reason is not None
        assert paper.selection_signals is not None


@pytest.mark.asyncio
async def test_select_node_grounds_canonical_reason():
    paper = make_paper("1706.03762")
    paper.is_canonical = True
    paper.citation_count = 100000
    paper.semantic_score = 0.9
    state = {
        **initial_state("Transformer"),
        "selected_papers": [paper],
        "paper_insights": [make_insight("1706.03762")],
    }
    out = await nodes.select_node(state)
    [stamped] = out["paper_insights"]
    assert stamped.selection_reason.primary == "canonical_milestone"
    assert "guaranteed a final slot" in (stamped.why_selected or "")


@pytest.mark.asyncio
async def test_select_node_marks_diversity_picks(monkeypatch):
    # Six papers in distinct roles (so the theme gate engages): with room for
    # five, later picks are diversity-driven and carry that primary reason.
    # The cap is pinned because the behaviour under test is "more candidates
    # than slots forces diversity", not the current field-mode default.
    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "FINAL_PAPER_COUNT", 5)
    roles = [
        PaperRole.FOUNDATIONAL,
        PaperRole.CORE_METHOD,
        PaperRole.MAJOR_IMPROVEMENT,
        PaperRole.SURVEY,
        PaperRole.APPLICATION,
        PaperRole.RECENT_DIRECTION,
    ]
    papers = [make_paper(str(i)) for i in range(1, 7)]
    for paper, role in zip(papers, roles):
        paper.llm_role = role
        paper.combined_score = 0.0
    insights = [make_insight(str(i)) for i in range(1, 7)]
    state = {
        **initial_state("Transformer"),
        "selected_papers": papers,
        "paper_insights": insights,
    }
    out = await nodes.select_node(state)
    assert len(out["selected_papers"]) == 5
    diversity = [
        p for p in out["selected_papers"] if p.selection_signals is not None and p.selection_signals.diversity
    ]
    assert diversity
    for paper in diversity:
        assert paper.selection_reason.primary == "diversity"


@pytest.mark.asyncio
async def test_extract_node_failure_yields_failed_status_not_fake():
    # When every model fails, each paper gets a failed-status record with a
    # labelled abstract fallback (never a fake "complete" insight), the real
    # category travels with it, and failed_papers names the papers.
    from research_agent.llm.router import LLMAllModelsFailed

    papers = [make_paper("1"), make_paper("2")]
    failure = LLMAllModelsFailed(
        [
            {
                "provider": "groq",
                "model": "openai/gpt-oss-120b",
                "category": "quota_exhausted",
                "error": "RateLimitError: tokens per day exceeded",
            }
        ]
    )
    docs = [
        {"paper_id": "1", "text": "t", "sections": []},
        {"paper_id": "2", "text": "t", "sections": []},
    ]
    with (
        patch.object(nodes, "extract_insights", AsyncMock(side_effect=failure)),
        # Pin the process-wide degraded flag off: a background API-job thread
        # can set it mid-run, which would make the lazy extract loop stop after
        # the first degraded record and flip this test spuriously.
        patch.object(nodes, "is_llm_degraded", return_value=False),
    ):
        out = await nodes.extract_node(
            {**initial_state("RAG"), "selected_papers": papers, "documents": docs}
        )
    assert [i.paper_id for i in out["paper_insights"]] == ["1", "2"]
    for insight in out["paper_insights"]:
        # Quota exhaustion is a known, retryable cause: DEGRADED, not FAILED.
        assert insight.status == PaperAnalysisStatus.ANALYSIS_DEGRADED
        assert insight.analysis_fail_category == "quota_exhausted"
        assert insight.is_metadata_only is True
    assert sum("full-text analysis unavailable" in e for e in out["errors"]) == 2
    assert any("llm-quota" in e for e in out["errors"])
    assert out["run_metadata"]["failed_papers"] == ["1", "2"]
    # Failed analyses persist too — that is how retries know what to redo.
    from research_agent.storage import db as store

    with store.session_scope() as session:
        row = session.query(store.PaperModel).filter_by(paper_id="1").one_or_none()
        assert row is not None
        assert row.analysis_status == "analysis_degraded"


@pytest.mark.asyncio
async def test_extract_node_stops_once_the_profile_target_is_met():
    """Phase 3: extraction is lazy. A pool bigger than the quick profile can
    absorb only burns calls until the final count is met, then cancels the
    rest. Canonical papers are prioritized (extracted first)."""
    from research_agent.config.settings import settings

    _, extract_target = resolve_from_builtin()
    papers = [make_paper(str(i)) for i in range(9)]
    papers[0].is_canonical = True
    docs = [{"paper_id": p.paper_id, "text": "t", "sections": []} for p in papers]

    async def fake_extract(paper, *args, **kwargs):
        return make_insight(paper.paper_id)

    with (
        patch.object(nodes, "extract_insights", side_effect=fake_extract) as mock,
        patch.object(nodes, "is_llm_degraded", return_value=False),
    ):
        out = await nodes.extract_node(
            {**initial_state("RAG"), "selected_papers": papers, "documents": docs}
        )
    call_order = [c.args[0].paper_id for c in mock.call_args_list]
    assert call_order[0] == "0"  # canonical first
    # One whole concurrency wave of overshoot is allowed; the tail is not run.
    assert len(call_order) <= extract_target + settings.LLM_MAX_CONCURRENT_ANALYSES
    assert len(call_order) < len(papers)  # the back half of the pool never burned quota
    assert len(out["paper_insights"]) == len(call_order)
    assert out["run_metadata"]["extract_target"] == extract_target
    assert out["run_metadata"]["extract_attempted"] == len(call_order)


@pytest.mark.asyncio
async def test_extract_node_halts_immediately_when_degraded():
    """Phase 3: as soon as the LLM reports a spent quota the loop stops and
    cancels in-flight work instead of fabricating abstract-only summaries for
    the whole pool. This is what keeps a degraded run from burning the rest of
    the run's budget on placeholder records."""
    from research_agent.config.settings import settings

    papers = [make_paper(str(i)) for i in range(6)]
    docs = [{"paper_id": p.paper_id, "text": "t", "sections": []} for p in papers]

    async def fake_extract(paper, *args, **kwargs):
        return make_insight(paper.paper_id)

    with (
        patch.object(nodes, "extract_insights", side_effect=fake_extract) as mock,
        patch.object(nodes, "is_llm_degraded", return_value=True),
    ):
        out = await nodes.extract_node(
            {**initial_state("RAG"), "selected_papers": papers, "documents": docs}
        )
    # Only the initial concurrency wave ran; the remaining papers were skipped.
    assert mock.await_count == settings.LLM_MAX_CONCURRENT_ANALYSES
    assert len(out["paper_insights"]) == settings.LLM_MAX_CONCURRENT_ANALYSES
    assert out["run_metadata"]["extract_attempted"] == settings.LLM_MAX_CONCURRENT_ANALYSES


def resolve_from_builtin():
    from research_agent.ranking.pipeline import resolve_corpus_limits

    return resolve_corpus_limits("field")


@pytest.mark.asyncio
async def test_extract_node_keeps_validation_warnings_for_genuine_extractions():
    # A genuine (non-metadata-only) extraction with missing fields must keep
    # its meaningful per-field warnings — only fallback insights are silent.
    paper = make_paper("1")
    incomplete = make_insight("1")
    incomplete.problem = ""
    doc = {"paper_id": "1", "text": "t", "sections": []}
    with (
        patch.object(nodes, "extract_insights", AsyncMock(return_value=incomplete)),
        patch.object(nodes, "is_llm_degraded", return_value=False),
    ):
        out = await nodes.extract_node(
            {**initial_state("RAG"), "selected_papers": [paper], "documents": [doc]}
        )
    assert any("validate 1: Missing or invalid required field: problem" in e for e in out["errors"])
    assert not any("llm-degraded" in e for e in out["errors"])


@pytest.mark.asyncio
async def test_parse_node_isolates_single_paper_failure():
    good, bad = make_paper("good"), make_paper("bad")

    def fake_process(paper: PaperMetadata) -> dict:
        if paper.paper_id == "bad":
            raise RuntimeError("pdf corrupt")
        return {"text": "full text", "sections": [], "page_count": 1}

    with patch.object(nodes, "process_paper", side_effect=fake_process):
        out = await nodes.parse_node({**initial_state("RAG"), "selected_papers": [good, bad]})
    assert [d["paper_id"] for d in out["documents"]] == ["good"]
    assert any("bad" in e for e in out["errors"])
    assert out["run_metadata"]["failed_papers"] == ["bad"]


@pytest.mark.asyncio
async def test_parse_node_keeps_pages_and_chunks():
    """Page texts and section chunks must survive into the workflow document
    — dropping page_texts used to erase every page number downstream."""
    paper = make_paper("1706.03762")
    body = "word " * 400

    def fake_process(_paper: PaperMetadata) -> dict:
        return {
            "text": body + "\n",
            "page_texts": [body],
            "sections": [
                {
                    "title": "Introduction",
                    "number": "1",
                    "level": 1,
                    "content": body,
                    "page": 1,
                    "char_start": 0,
                    "char_end": len("Introduction"),
                }
            ],
            "page_count": 1,
            "pdf_sha256": "abc",
            "extractor_version": "2",
            "extracted_at": "2026-01-01T00:00:00",
        }

    with patch.object(nodes, "process_paper", side_effect=fake_process):
        out = await nodes.parse_node({**initial_state("RAG"), "selected_papers": [paper]})
    (doc,) = out["documents"]
    assert doc["page_texts"] == [body]
    assert doc["pdf_sha256"] == "abc"
    assert len(doc["chunks"]) >= 2
    assert doc["chunks"][0]["section"] == "Introduction"
    assert doc["chunks"][0]["page"] == 1


@pytest.mark.asyncio
async def test_map_timeline_path_landscape_nodes():
    insights = [make_insight("1")]
    themes = [ResearchTheme(theme="T", papers=["1"])]
    rels = [Relationship(source="1", relation="addresses", target="1")]
    with (
        patch.object(nodes, "detect_themes", AsyncMock(return_value=themes)),
        patch.object(nodes, "detect_relationships", AsyncMock(return_value=rels)),
    ):
        mapped = await nodes.map_node({**initial_state("RAG"), "paper_insights": insights})
    assert mapped == {"themes": themes, "relationships": rels}

    timeline = await nodes.timeline_node({**initial_state("RAG"), "paper_insights": insights})
    assert timeline["timeline"][0]["paper_id"] == "1"

    path = await nodes.reading_path_node({**initial_state("RAG"), "paper_insights": insights})
    assert isinstance(path["reading_path"][0], ReadingStep)

    with patch.object(nodes, "generate_topic_overview", AsyncMock(return_value="A narrative.")):
        landscape = await nodes.landscape_node(
            {
                **initial_state("RAG"),
                "paper_insights": insights,
                "themes": themes,
                "relationships": rels,
                "timeline": timeline["timeline"],
                "reading_path": path["reading_path"],
            }
        )
    assert landscape["research_landscape"]["topic"] == "RAG"
    assert landscape["research_landscape"]["topic_overview"] == "A narrative."
    assert landscape["run_metadata"]["status"] == "completed"


@pytest.mark.asyncio
async def test_run_research_end_to_end_mocked():
    papers = [make_paper("1")]
    insights = [make_insight("1")]
    themes = [ResearchTheme(theme="T", papers=["1"])]
    rels: list = []
    with (
        patch.object(
            nodes,
            "expand_queries",
            AsyncMock(return_value={"queries": ["q1"], "canonical_titles": []}),
        ),
        patch.object(
            nodes,
            "search_many",
            AsyncMock(return_value={"papers": papers, "raw_count": 1, "errors": []}),
        ),
        patch.object(nodes, "deduplicate", return_value=(papers, 0)),
        patch.object(nodes, "enrich_citations", AsyncMock(return_value={})),
        patch.object(nodes, "rank_papers", AsyncMock(return_value=papers)),
        patch.object(
            nodes,
            "process_paper",
            return_value={"text": "text", "sections": [], "page_count": 1},
        ),
        patch.object(nodes, "extract_insights", AsyncMock(return_value=insights[0])),
        patch.object(nodes, "validate_insights", return_value=[]),
        patch.object(nodes, "detect_themes", AsyncMock(return_value=themes)),
        patch.object(nodes, "detect_relationships", AsyncMock(return_value=rels)),
        patch.object(nodes, "generate_topic_overview", AsyncMock(return_value="A narrative.")),
    ):
        final = await run_research("RAG", run_id="test-run")
    assert final["run_id"] == "test-run"
    assert final["expanded_queries"] == ["RAG", "q1"]
    assert [p.paper_id for p in final["selected_papers"]] == ["1"]
    assert [i.paper_id for i in final["paper_insights"]] == ["1"]
    assert final["research_landscape"]["topic"] == "RAG"
    assert final["research_landscape"]["topic_overview"] == "A narrative."
    assert final["research_landscape"]["key_papers"][0]["paper_id"] == "1"


def test_build_graph_compiles():
    assert build_graph() is not None


@pytest.mark.asyncio
async def test_expand_queries_node_records_fallback_reason():
    # A silent rule-based fallback hid a dead LLM model; the reason must
    # land in the run's errors so the UI (and operator) sees the cause.
    with patch.object(
        nodes,
        "expand_queries",
        AsyncMock(
            return_value={
                "queries": ["Transformer methods"],
                "canonical_titles": [],
                "error": "LLMDegradedError: model retired",
            }
        ),
    ):
        out = await nodes.expand_queries_node(initial_state("Transformer"))
    assert out["expanded_queries"][0] == "Transformer"
    assert any("expand_queries: LLMDegradedError: model retired" in e for e in out["errors"])


@pytest.mark.asyncio
async def test_citations_node_records_enrichment_failure():
    papers = [make_paper("1706.03762")]
    with patch.object(
        nodes, "enrich_citations", AsyncMock(side_effect=RuntimeError("s2 throttled"))
    ):
        out = await nodes.citations_node({**initial_state("RAG"), "candidate_papers": papers})
    assert out["run_metadata"]["cited_count"] == 0
    # Recorded as metadata, never as an `errors` entry: `errors` is what
    # record_run_node reads to decide the run is degraded, and a throttled
    # Semantic Scholar is not a spent LLM budget (invariants 6 and 12).
    assert "errors" not in out
    assert out["run_metadata"]["citations_unavailable"] is True
    assert "s2 throttled" in out["run_metadata"]["citations_error"]


@pytest.mark.asyncio
async def test_map_node_records_mapping_failure_reasons():
    async def fake_themes(insights, errors=None, max_themes=None):
        assert max_themes == 3  # quick profile: a 5-paper corpus gets ~3 themes
        if errors is not None:
            errors.append("LLMDegradedError: model retired")
        return []

    async def fake_rels(insights, errors=None):
        if errors is not None:
            errors.append("LLMDegradedError: model retired")
        return []

    with (
        patch.object(nodes, "detect_themes", side_effect=fake_themes),
        patch.object(nodes, "detect_relationships", side_effect=fake_rels),
    ):
        out = await nodes.map_node({**initial_state("RAG"), "paper_insights": []})
    assert out["themes"] == []
    assert any("map/themes: LLMDegradedError" in e for e in out["errors"])
    assert any("map/relationships: LLMDegradedError" in e for e in out["errors"])


@pytest.mark.asyncio
async def test_extract_node_reports_real_llm_failure_reason():
    # When extraction fails for a non-quota reason (retired model, bad key),
    # the per-paper record must name it — not "LLM quota exhausted".
    from research_agent.llm.router import LLMAllModelsFailed

    paper = make_paper("9")
    failure = LLMAllModelsFailed(
        [
            {
                "provider": "groq",
                "model": "x",
                "category": "retired_model",
                "error": "BadRequestError: model `x` has been decommissioned",
            }
        ]
    )
    doc = {"paper_id": "9", "text": "t", "sections": []}
    with patch.object(nodes, "extract_insights", AsyncMock(side_effect=failure)):
        out = await nodes.extract_node(
            {**initial_state("RAG"), "selected_papers": [paper], "documents": [doc]}
        )
    assert any("decommissioned" in e for e in out["errors"])
    assert any("retired_model" in e for e in out["errors"])
    (insight,) = out["paper_insights"]
    assert insight.analysis_fail_category == "retired_model"
    assert "decommissioned" in (insight.analysis_error or "")


def _landscape_state(papers, insights, errors=None):
    from research_agent.models.schemas import ResearchTheme

    return {
        **initial_state("RAG"),
        "selected_papers": papers,
        "paper_insights": insights,
        "themes": [ResearchTheme(theme="T", description="d", papers=["1"])],
        "relationships": [],
        "timeline": [],
        "reading_path": [],
        "errors": errors or [],
        "run_metadata": {"parsed_count": len(papers)},
    }


@pytest.mark.asyncio
async def test_landscape_reports_overview_claims_lost_as_partial():
    """A one-sentence overview is otherwise indistinguishable from a model that
    simply had little to say, so dropped claims downgrade the run's reported
    truth while the overview itself still renders."""
    papers = [make_paper("1")]
    state = _landscape_state(papers, [make_insight("1")])
    state["errors"] = [
        "landscape/overview: dropped direct_evidence claim 'Reranking dominates.': claim has no anchors"
    ]
    with patch.object(nodes, "generate_topic_overview", AsyncMock(return_value="Short.")):
        out = await nodes.landscape_node(state)
    assert out["run_metadata"]["pipeline_status"]["overview"] == "partial"
    assert out["run_metadata"]["overall"] == "partial"


@pytest.mark.asyncio
async def test_unavailable_overview_does_not_downgrade_the_run():
    """generate_topic_overview documents that a failure degrades to None
    without marking the run degraded, because the templated overview line still
    renders. An LLM outage is reported through analysis_degraded instead."""
    papers = [make_paper("1")]
    with patch.object(nodes, "generate_topic_overview", AsyncMock(return_value=None)):
        out = await nodes.landscape_node(_landscape_state(papers, [make_insight("1")]))
    assert out["run_metadata"]["pipeline_status"]["overview"] == "unavailable"
    assert out["run_metadata"]["overall"] == "complete"
    # and the landscape still carries a usable overview line
    assert out["research_landscape"]["overview"]


@pytest.mark.asyncio
async def test_a_crashed_mapping_stage_is_not_reported_as_complete():
    """A live run had the mapping stage raise (a list[str] field concatenated as
    a string). The error was recorded as a bare "map: ...", which matched neither
    the map/themes nor map/relationships prefix, so the run reported both stages
    complete and overall complete -- with zero themes and zero relationships on
    screen. The run's reported truth must follow the failure."""
    papers = [make_paper("1"), make_paper("2")]

    with (
        patch.object(
            nodes, "detect_themes", AsyncMock(side_effect=TypeError("sequence item 4: expected str instance, list found"))
        ),
        patch.object(nodes, "detect_relationships", AsyncMock(side_effect=TypeError("sequence item 4: expected str instance, list found"))),
        patch.object(nodes, "generate_topic_overview", AsyncMock(return_value="Overview.")),
    ):
        mapped = await nodes.map_node(
            {**initial_state("RAG", run_mode="field"), "paper_insights": [make_insight("1"), make_insight("2")]}
        )
        out = await nodes.landscape_node(
            {
                **_landscape_state(papers, [make_insight("1")]),
                "themes": mapped.get("themes", []),
                "relationships": mapped.get("relationships", []),
                "errors": mapped.get("errors", []),
            }
        )

    stage = out["run_metadata"]["pipeline_status"]
    # both stages that died are named, so neither reads as a clean empty result
    assert any(e.startswith("map/themes:") for e in out["errors"]), out["errors"]
    assert any(e.startswith("map/relationships:") for e in out["errors"]), out["errors"]
    assert stage["themes"] == "failed"
    assert stage["relationships"] == "failed"
    assert out["run_metadata"]["overall"] == "partial"


@pytest.mark.asyncio
async def test_landscape_forwards_corpus_context_to_the_overview():
    """The overview states how many papers it is based on and refuses synthesis
    for a single source, both of which come from the corpus context, so the node
    has to hand it over rather than letting the overview infer it."""
    from research_agent.models.schemas import (
        CorpusContext,
        CorpusPaper,
        CorpusTier,
        LandscapeMode,
    )

    ctx = CorpusContext(
        mode=LandscapeMode.TOPIC,
        tier=CorpusTier.SYNTHESIZABLE,
        corpus_size=2,
        papers=[CorpusPaper(paper_id="1", title="One"), CorpusPaper(paper_id="2", title="Two")],
    )
    seen = {}

    async def _fake(topic, insights, themes, rels, timeline, path, corpus=None, errors=None):
        seen["corpus"] = corpus
        return "Grounded."

    state = _landscape_state([make_paper("1")], [make_insight("1")])
    state["corpus_context"] = ctx
    with patch.object(nodes, "generate_topic_overview", _fake):
        await nodes.landscape_node(state)
    assert seen["corpus"] is ctx
    assert seen["corpus"].corpus_size == 2


@pytest.mark.asyncio
async def test_overview_error_is_reported_onto_the_run():
    """Claim-level losses must reach the pipeline's error list, not just a log."""
    papers = [make_paper("1")]

    async def _fake(topic, insights, themes, rels, timeline, path, corpus=None, errors=None):
        errors.append("dropped speculation claim 'Soon solved.': speculation claims are not included")
        return "Grounded prose."

    with patch.object(nodes, "generate_topic_overview", _fake):
        out = await nodes.landscape_node(_landscape_state(papers, [make_insight("1")]))
    assert any("landscape/overview" in e for e in out["errors"])
    assert any("speculation" in e for e in out["errors"])


@pytest.mark.asyncio
@patch.object(nodes, "generate_topic_overview", AsyncMock(return_value="Overview."))
async def test_landscape_node_reports_complete_when_all_succeed():
    papers = [make_paper("1")]
    out = await nodes.landscape_node(_landscape_state(papers, [make_insight("1")]))
    assert out["run_metadata"]["status"] == "completed"
    assert out["run_metadata"]["overall"] == "complete"
    assert out["run_metadata"]["pipeline_status"]["analyses_complete"] == 1
    assert out["run_metadata"]["pipeline_status"]["overall"] == "complete"


@pytest.mark.asyncio
@patch.object(nodes, "generate_topic_overview", AsyncMock(return_value="Overview."))
async def test_landscape_node_reports_partial_when_analysis_failed():
    from research_agent.extraction.paper_extractor import build_failed_insight

    papers = [make_paper("1"), make_paper("2")]
    failed = build_failed_insight(make_paper("2"), "quota exhausted", "quota_exhausted")
    out = await nodes.landscape_node(_landscape_state(papers, [make_insight("1"), failed]))
    assert out["run_metadata"]["overall"] == "partial"
    status = out["run_metadata"]["pipeline_status"]
    assert status["analyses_complete"] == 1
    assert status["analyses_failed"] == 1
    assert status["overall"] == "partial"


@pytest.mark.asyncio
@patch.object(nodes, "generate_topic_overview", AsyncMock(return_value="Overview."))
async def test_landscape_node_reports_failed_when_nothing_usable():
    from research_agent.extraction.paper_extractor import build_failed_insight

    papers = [make_paper("1")]
    failed = build_failed_insight(make_paper("1"), "quota exhausted", "quota_exhausted")
    out = await nodes.landscape_node(_landscape_state(papers, [failed]))
    assert out["run_metadata"]["overall"] == "failed"


@pytest.mark.asyncio
async def test_landscape_failure_returns_the_full_landscape_shape():
    # Returning `{}` on the no-relevant-papers path crashed the page on
    # `landscape.key_papers.length`. Every collection field must be a list.
    out = await nodes.landscape_node(
        {**_landscape_state([], []), "topic": "sdfg", "expanded_queries": ["sdfg"]}
    )
    landscape = out["research_landscape"]
    assert isinstance(landscape, dict)
    for field in (
        "key_papers",
        "themes",
        "timeline",
        "relationships",
        "reading_path",
        "current_directions",
        "sources",
    ):
        assert isinstance(landscape[field], list), f"{field} must be a list, not missing"
    # No insights means no key papers (the crash was `key_papers.length`).
    assert landscape["key_papers"] == []
    assert landscape["topic"] == "sdfg"
    assert out["run_metadata"]["failure_reason"] == "no_relevant_papers"


@pytest.mark.asyncio
@patch.object(nodes, "generate_topic_overview", AsyncMock(return_value="Overview."))
async def test_landscape_node_counts_degraded_insights():
    from research_agent.extraction.paper_extractor import build_failed_insight

    papers = [make_paper("1")]
    degraded = build_failed_insight(make_paper("1"), "quota exhausted", "quota_exhausted")
    degraded.status = PaperAnalysisStatus.ANALYSIS_DEGRADED
    out = await nodes.landscape_node(_landscape_state(papers, [degraded]))
    assert out["run_metadata"]["overall"] == "failed"
    status = out["run_metadata"]["pipeline_status"]
    assert status["analyses_degraded"] == 1
    assert status["analyses_failed"] == 0
    assert status["analysis_stage"] == "degraded"


@pytest.mark.asyncio
@patch.object(nodes, "generate_topic_overview", AsyncMock(return_value="Overview."))
async def test_landscape_node_reports_partial_when_llm_degraded(monkeypatch):
    # Quota exhausted mid-run (after some papers analyzed): even with all
    # full-text analyses present the run must report PARTIAL, never COMPLETE.
    papers = [make_paper("1")]
    monkeypatch.setattr(nodes, "is_llm_degraded", lambda: True)
    out = await nodes.landscape_node(_landscape_state(papers, [make_insight("1")]))
    assert out["run_metadata"]["overall"] == "partial"
    status = out["run_metadata"]["pipeline_status"]
    assert status["analyses_complete"] == 1
    assert status["analyses_degraded"] == 0
    assert status["analysis_stage"] == "degraded"
    assert status["overall"] == "partial"


@pytest.mark.asyncio
async def test_extract_node_uses_abstract_scope_without_text():
    # A parsed-but-empty document falls back to abstract-scope analysis, and
    # the scope travels into the extractor call.
    paper = make_paper("1")
    paper.abstract = "Abstract about retrieval methods."
    doc = {"paper_id": "1", "text": "", "digest": "", "sections": []}
    returned = make_insight("1")
    with patch.object(nodes, "extract_insights", AsyncMock(return_value=returned)) as mock:
        out = await nodes.extract_node(
            {**initial_state("RAG"), "selected_papers": [paper], "documents": [doc]}
        )
    assert mock.await_count == 1
    assert mock.call_args.kwargs.get("scope") == "abstract_only"
    assert mock.call_args.args[1] == "Abstract about retrieval methods."
    assert out["paper_insights"] == [returned]


@pytest.mark.asyncio
async def test_extract_node_fails_honestly_without_any_source():
    paper = make_paper("1")
    paper.abstract = ""
    doc = {"paper_id": "1", "text": "", "digest": "", "sections": []}
    with patch.object(nodes, "extract_insights", AsyncMock()) as mock:
        out = await nodes.extract_node(
            {**initial_state("RAG"), "selected_papers": [paper], "documents": [doc]}
        )
    mock.assert_not_called()
    (insight,) = out["paper_insights"]
    assert insight.status == PaperAnalysisStatus.ANALYSIS_FAILED
    assert out["run_metadata"]["failed_papers"] == ["1"]


@pytest.mark.asyncio
async def test_extract_node_deep_pass_only_for_top_papers(monkeypatch):
    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "LLM_DEEP_PASS_TOP_N", 1)
    top = make_paper("top")
    top.combined_score = 0.9
    low = make_paper("low")
    low.combined_score = 0.1
    sections = [
        {
            "title": "Model Architecture",
            "number": "3",
            "level": 1,
            "content": "architecture details here",
            "page": 3,
            "char_start": 0,
            "char_end": 10,
        }
    ]
    docs = [
        {"paper_id": "top", "text": "t", "digest": "d", "sections": sections},
        {"paper_id": "low", "text": "t", "digest": "d", "sections": sections},
    ]
    seen: dict = {}

    async def fake_extract(paper, *args, **kwargs):
        seen[paper.paper_id] = kwargs.get("deep_pass_sections")
        return make_insight(paper.paper_id)

    with patch.object(nodes, "extract_insights", side_effect=fake_extract):
        await nodes.extract_node(
            {**initial_state("RAG"), "selected_papers": [top, low], "documents": docs}
        )
    assert seen["top"] == ["Model Architecture"]
    assert seen["low"] in (None, [])


@pytest.mark.asyncio
async def test_extract_node_reuses_stored_analysis_across_runs():
    """A second extract of the same paper+content+model must reuse the
    DB-cached analysis and make NO new LLM call (cache key = content hash +
    prompt + schema + model/provider)."""
    from research_agent.config.settings import settings

    paper = make_paper("1706.03762")
    doc = {
        "paper_id": "1706.03762",
        "text": "full text",
        "digest": "digest text",
        "sections": [],
        "pdf_sha256": "deadbeef",
    }
    insight = make_insight("1706.03762")
    insight.provider = settings.LLM_PROVIDER or "groq"
    insight.model = settings.LLM_MODEL

    state = {**initial_state("Transformer"), "selected_papers": [paper], "documents": [doc]}

    with patch.object(nodes, "extract_insights", AsyncMock(return_value=insight)) as mock:
        first = await nodes.extract_node(state)
        second = await nodes.extract_node(state)

    assert mock.await_count == 1  # second run came from the cache
    assert len(first["paper_insights"]) == len(second["paper_insights"]) == 1
    assert second["paper_insights"][0].paper_id == "1706.03762"
    assert any("reused stored analysis" in e for e in second["errors"])


@pytest.mark.asyncio
async def test_extract_node_cache_misses_when_model_changes(monkeypatch):
    """The cache key includes the model/provider: swapping the model forces a
    fresh extraction instead of reusing a result produced by another model."""
    from research_agent.config.settings import settings

    paper = make_paper("1")
    doc = {
        "paper_id": "1",
        "text": "full text",
        "digest": "digest text",
        "sections": [],
        "pdf_sha256": "deadbeef",
    }
    insight = make_insight("1")
    insight.provider = settings.LLM_PROVIDER or "groq"
    insight.model = settings.LLM_MODEL
    state = {**initial_state("RAG"), "selected_papers": [paper], "documents": [doc]}

    with patch.object(nodes, "extract_insights", AsyncMock(return_value=insight)) as mock:
        await nodes.extract_node(state)
        await nodes.extract_node(state)
    assert mock.await_count == 1  # identical second run reuses the cache

    monkeypatch.setattr(settings, "LLM_MODEL", "openai/gpt-oss-20b")
    with patch.object(nodes, "extract_insights", AsyncMock(return_value=insight)) as mock2:
        await nodes.extract_node(state)
    assert mock2.await_count == 1  # different model -> cache key mismatch -> fresh call


# --- Phase 4: single-paper mode + honest failure -------------------------------


@pytest.mark.asyncio
async def test_paper_mode_skips_query_expansion_llm():
    # The query is already a paper title; expansion exists to invent variants
    # for a field, so calling the LLM here is pure waste.
    with patch.object(nodes, "expand_queries", AsyncMock()) as fake:
        out = await nodes.expand_queries_node(
            {**initial_state("Attention Is All You Need", run_mode="paper")}
        )
    fake.assert_not_awaited()
    assert out["expanded_queries"] == ["Attention Is All You Need"]


@pytest.mark.asyncio
async def test_paper_mode_discovery_passes_the_seeded_paper_through():
    matched = make_paper("1706.03762")
    matched.is_canonical = True
    with patch.object(nodes, "search_many", AsyncMock()) as fake:
        out = await nodes.discover_node(
            {
                **initial_state("Attention Is All You Need", run_mode="paper"),
                "exact_match_paper_id": "1706.03762",
                "candidate_papers": [matched],
            }
        )
    fake.assert_not_awaited()
    # No candidate key returned, so the seeded list survives the merge.
    assert "candidate_papers" not in out
    assert out["run_metadata"]["candidate_count"] == 1
    assert out["run_metadata"]["mode"] == "paper"


@pytest.mark.asyncio
async def test_paper_mode_skips_the_rerank_llm():
    matched = make_paper("1706.03762")
    with patch.object(nodes, "rank_papers", AsyncMock()) as fake:
        out = await nodes.rank_node(
            {
                **initial_state("Attention Is All You Need", run_mode="paper"),
                "candidate_papers": [matched],
            }
        )
    fake.assert_not_awaited()
    assert [p.paper_id for p in out["selected_papers"]] == ["1706.03762"]


@pytest.mark.asyncio
async def test_paper_mode_selects_exactly_one_paper():
    # Three insights exist, but the query named one paper: the answer is that
    # paper and none of the others.
    papers = [make_paper("1"), make_paper("2"), make_paper("3")]
    insights = [make_insight(p.paper_id) for p in papers]
    out = await nodes.select_node(
        {
            **initial_state("Attention Is All You Need", run_mode="paper"),
            "selected_papers": papers,
            "paper_insights": insights,
        }
    )
    assert len(out["selected_papers"]) == 1


@pytest.mark.asyncio
async def test_paper_mode_skips_theme_and_relationship_synthesis():
    with (
        patch.object(nodes, "detect_themes", AsyncMock()) as themes,
        patch.object(nodes, "detect_relationships", AsyncMock()) as rels,
    ):
        out = await nodes.map_node(
            {
                **initial_state("Attention Is All You Need", run_mode="paper"),
                "paper_insights": [make_insight("1")],
            }
        )
    themes.assert_not_awaited()
    rels.assert_not_awaited()
    assert out["themes"] == [] and out["relationships"] == []


@pytest.mark.asyncio
async def test_landscape_refuses_to_synthesize_from_abstract_placeholders_only():
    # A run that read nothing real must not render a confident-looking field
    # overview built from titles and snippets.
    from research_agent.extraction.paper_extractor import build_failed_insight

    with patch.object(
        nodes, "generate_topic_overview", AsyncMock(return_value="Overview.")
    ) as fake:
        out = await nodes.landscape_node(
            _landscape_state(
                [make_paper("1")],
                [build_failed_insight(make_paper("1"), "no text", "unknown")],
                errors=[],
            )
        )
    fake.assert_not_awaited()
    # No overview was synthesized, but the landscape is still shaped (arrays
    # present) so the page can render the honest failure without crashing.
    landscape = out["research_landscape"]
    assert isinstance(landscape, dict)
    assert isinstance(landscape["key_papers"], list)
    assert out["run_metadata"]["failure_reason"] == "no_relevant_papers"
    assert out["run_metadata"]["overall"] == "failed"
    assert any("no paper analysis cleared the relevance bar" in e for e in out["errors"])


@pytest.mark.asyncio
async def test_landscape_records_the_queries_that_were_tried():
    with patch.object(nodes, "generate_topic_overview", AsyncMock()) as fake:
        out = await nodes.landscape_node(
            {
                **_landscape_state([], []),
                "topic": "Nitya",
                "expanded_queries": ["Nitya", "Nitya AI", "Nitya agent"],
            }
        )
    fake.assert_not_awaited()
    assert out["run_metadata"]["searched_queries"] == ["Nitya", "Nitya AI", "Nitya agent"]


@pytest.mark.asyncio
async def test_rank_node_reports_when_nothing_clears_the_relevance_bar():
    # Fails fast, before any PDF parsing/extraction spend, and says what it tried.
    async def _empty_pool(candidates, topic, top_n=None, stats=None):
        if stats is not None:
            stats.update({"relevance_floor": 0.4, "candidates_passed": 0,
                          "candidates_filtered": 1})
        return []

    with patch.object(nodes, "rank_papers", AsyncMock(side_effect=_empty_pool)):
        out = await nodes.rank_node(
            {
                **initial_state("Nitya"),
                "candidate_papers": [make_paper("1")],
                "expanded_queries": ["Nitya", "Nitya AI"],
            }
        )
    assert out["ranked_papers"] == []
    assert out["run_metadata"]["no_relevant_papers"] is True
    assert any("no candidate cleared the relevance bar" in e for e in out["errors"])
    assert any("Nitya AI" in e for e in out["errors"])


@pytest.mark.asyncio
async def test_rank_node_records_floor_statistics():
    async def _pool_with_stats(candidates, topic, top_n=None, stats=None):
        if stats is not None:
            stats.update({"relevance_floor": 0.65, "candidates_passed": 2,
                          "candidates_filtered": 4})
        return [make_paper("1")]

    with patch.object(nodes, "rank_papers", AsyncMock(side_effect=_pool_with_stats)):
        out = await nodes.rank_node(
            {**initial_state("RAG"), "candidate_papers": [make_paper("1")]}
        )
    assert out["run_metadata"]["candidates_passed"] == 2
    assert out["run_metadata"]["candidates_filtered"] == 4
    assert out["run_metadata"]["relevance_floor"] == pytest.approx(0.65)


@pytest.mark.asyncio
async def test_parse_node_carries_detected_figures_into_the_document():
    """Figures detected during parsing must reach extraction.

    The parse step recorded nothing figure-related on the document, so the
    extraction call received an empty figure list and no figure-sourced claim
    could ever be supported — even though the parser had just read the labels.
    """
    paper = make_paper("1706.03762")
    figure = {
        "figure_key": "figure_1",
        "figure_number": 1,
        "page": 3,
        "caption": "Figure 1: The Transformer - model architecture.",
        "source_kind": "raster",
        "text_text": "",
        "ocr_text": "Feed Forward\nAdd & Norm",
        "ocr_status": "ok",
    }

    def fake_process(_paper: PaperMetadata) -> dict:
        return {"text": "body " * 200, "sections": [], "page_count": 2, "figures": [figure]}

    with patch.object(nodes, "process_paper", side_effect=fake_process):
        out = await nodes.parse_node({**initial_state("RAG"), "selected_papers": [paper]})
    (doc,) = out["documents"]
    assert doc["figures"] == [figure]


@pytest.mark.asyncio
async def test_parse_node_defaults_missing_figures_to_an_empty_list():
    """A paper with no figures must not leave the key absent: the extract step
    reads it unconditionally, and a missing key is a KeyError risk there."""
    paper = make_paper("p1")

    with patch.object(nodes, "process_paper", side_effect=lambda p: {"text": "x", "sections": []}):
        out = await nodes.parse_node({**initial_state("RAG"), "selected_papers": [paper]})
    (doc,) = out["documents"]
    assert doc["figures"] == []


@pytest.mark.asyncio
async def test_parse_node_stores_figures_so_they_survive_the_run():
    """Figures must be persisted, not just passed in memory: the figures API
    serves them on a later request, after the run has finished."""
    paper = make_paper("1706.03762")
    figure = {
        "figure_key": "figure_1",
        "figure_number": 1,
        "page": 3,
        "caption": "Figure 1: The Transformer - model architecture.",
        "source_kind": "raster",
        "text_text": "",
        "ocr_text": "Feed Forward",
        "ocr_status": "ok",
    }
    saved: list[tuple[str, list]] = []

    def fake_save_figures(session, paper_id, figures, version, content_hash=None):
        saved.append((paper_id, list(figures)))

    with (
        patch.object(nodes, "process_paper", side_effect=lambda p: {"text": "x", "sections": [], "figures": [figure]}),
        patch.object(nodes.store, "save_figures", side_effect=fake_save_figures),
    ):
        await nodes.parse_node({**initial_state("RAG"), "selected_papers": [paper]})
    assert saved == [("1706.03762", [figure])]


@pytest.mark.asyncio
async def test_figure_store_failure_never_fails_the_parse():
    """A storage problem costs the figure panel, not the paper."""
    paper = make_paper("p1")
    figure = {"figure_key": "figure_1", "page": 1, "ocr_text": "x", "ocr_status": "ok"}

    def boom(*_a, **_k):
        raise RuntimeError("db down")

    with (
        patch.object(nodes, "process_paper", side_effect=lambda p: {"text": "hello", "sections": [], "figures": [figure]}),
        patch.object(nodes.store, "save_figures", side_effect=boom),
    ):
        out = await nodes.parse_node({**initial_state("RAG"), "selected_papers": [paper]})
    assert out["documents"][0]["figures"] == [figure]
    assert not out["errors"]


@pytest.mark.asyncio
async def test_extract_node_hands_figures_to_the_extraction_call():
    """End of the chain: the document's figures must be the ones the extractor
    is given, and must not cost an extra LLM call."""
    paper = make_paper("1706.03762")
    figure = {
        "figure_key": "figure_1",
        "page": 3,
        "caption": "Figure 1: architecture",
        "source_kind": "raster",
        "text_text": "",
        "ocr_text": "Feed Forward",
        "ocr_status": "ok",
    }
    seen: list = []

    async def fake_extract(paper_arg, source, sections, **kwargs):
        seen.append(kwargs.get("figures"))
        return make_insight(paper.paper_id)

    doc = {"paper_id": paper.paper_id, "text": "body " * 300, "sections": [], "figures": [figure]}
    with patch.object(nodes, "extract_insights", side_effect=fake_extract):
        await nodes.extract_node(
            {**initial_state("RAG"), "selected_papers": [paper], "documents": [doc]}
        )
    assert seen == [[figure]]
