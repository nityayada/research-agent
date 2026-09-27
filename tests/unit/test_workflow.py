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
    # Canonical guarantee must evict, not grow: pool stays at PARSE_POOL_COUNT.
    from research_agent.config.settings import settings

    cap = settings.PARSE_POOL_COUNT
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
    # 5 complete papers + 1 canonical with no insight: canonical gets its
    # guaranteed slot by evicting the lowest-ranked paper, total stays at 5.
    from research_agent.config.settings import settings

    cap = settings.FINAL_PAPER_COUNT
    normals = []
    for i, score in enumerate([0.9, 0.8, 0.7, 0.6, 0.5]):
        p = make_paper(str(i))
        p.combined_score = score
        normals.append(p)
    canonical = make_paper("1706.03762")
    canonical.title = "Attention Is All You Need"
    canonical.is_canonical = True
    canonical.citation_count = 100000
    insights = [make_insight(str(i)) for i in range(5)]

    state = {
        **initial_state("Transformer"),
        "selected_papers": [*normals, canonical],
        "paper_insights": insights,
    }
    out = await nodes.select_node(state)
    selected_ids = [p.paper_id for p in out["selected_papers"]]
    assert len(selected_ids) == cap
    assert "1706.03762" in selected_ids
    assert "4" not in selected_ids  # lowest score evicted
    insight_ids = [i.paper_id for i in out["paper_insights"]]
    assert sorted(insight_ids) == sorted(selected_ids)  # still aligned
    assert out["run_metadata"]["selected_count"] == cap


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
    with patch.object(nodes, "extract_insights", AsyncMock(side_effect=failure)):
        out = await nodes.extract_node(
            {**initial_state("RAG"), "selected_papers": papers, "documents": docs}
        )
    assert [i.paper_id for i in out["paper_insights"]] == ["1", "2"]
    for insight in out["paper_insights"]:
        assert insight.status == PaperAnalysisStatus.ANALYSIS_FAILED
        assert insight.analysis_fail_category == "quota_exhausted"
        assert insight.is_metadata_only is True
    assert sum("full-text analysis unavailable" in e for e in out["errors"]) == 2
    assert out["run_metadata"]["failed_papers"] == ["1", "2"]
    # Failed analyses persist too — that is how retries know what to redo.
    from research_agent.storage import db as store

    with store.session_scope() as session:
        row = session.query(store.PaperModel).filter_by(paper_id="1").one_or_none()
        assert row is not None
        assert row.analysis_status == "analysis_failed"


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
    ):
        final = await run_research("RAG", run_id="test-run")
    assert final["run_id"] == "test-run"
    assert final["expanded_queries"] == ["RAG", "q1"]
    assert [p.paper_id for p in final["selected_papers"]] == ["1"]
    assert [i.paper_id for i in final["paper_insights"]] == ["1"]
    assert final["research_landscape"]["topic"] == "RAG"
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
    assert any("s2 throttled" in e for e in out["errors"])


@pytest.mark.asyncio
async def test_map_node_records_mapping_failure_reasons():
    async def fake_themes(insights, errors=None):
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
async def test_landscape_node_reports_complete_when_all_succeed():
    papers = [make_paper("1")]
    out = await nodes.landscape_node(_landscape_state(papers, [make_insight("1")]))
    assert out["run_metadata"]["status"] == "completed"
    assert out["run_metadata"]["overall"] == "complete"
    assert out["run_metadata"]["pipeline_status"]["analyses_complete"] == 1
    assert out["run_metadata"]["pipeline_status"]["overall"] == "complete"


@pytest.mark.asyncio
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
async def test_landscape_node_reports_failed_when_nothing_usable():
    from research_agent.extraction.paper_extractor import build_failed_insight

    papers = [make_paper("1")]
    failed = build_failed_insight(make_paper("1"), "quota exhausted", "quota_exhausted")
    out = await nodes.landscape_node(_landscape_state(papers, [failed]))
    assert out["run_metadata"]["overall"] == "failed"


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
