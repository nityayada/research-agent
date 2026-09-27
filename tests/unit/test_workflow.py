"""Unit tests for the LangGraph research workflow (all external calls mocked)."""

from unittest.mock import AsyncMock, patch

import pytest

from research_agent.models.schemas import (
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
    # land a final slot via a metadata-derived placeholder insight.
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
    assert placeholder.paper_role == PaperRole.FOUNDATIONAL
    assert placeholder.is_metadata_only is True
    assert placeholder.problem  # abstract-derived summary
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
async def test_extract_node_metadata_fallback_warns_once_per_paper():
    # When extraction returns metadata-only insights (degraded LLM), skip the
    # per-field validate noise entirely: one concise warning per paper + one
    # global "llm-degraded" warning.
    papers = [make_paper("1"), make_paper("2")]
    meta1 = make_insight("1")
    meta1.is_metadata_only = True
    meta2 = make_insight("2")
    meta2.is_metadata_only = True
    docs = [
        {"paper_id": "1", "text": "t", "sections": []},
        {"paper_id": "2", "text": "t", "sections": []},
    ]
    with (
        patch.object(nodes, "extract_insights", AsyncMock(side_effect=[meta1, meta2])),
        patch.object(nodes, "is_llm_degraded", return_value=True),
    ):
        out = await nodes.extract_node(
            {**initial_state("RAG"), "selected_papers": papers, "documents": docs}
        )
    assert [i.paper_id for i in out["paper_insights"]] == ["1", "2"]
    assert not any("validate" in e for e in out["errors"])
    assert sum("metadata summary used" in e for e in out["errors"]) == 2
    assert sum("llm-degraded" in e for e in out["errors"]) == 1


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
    # When extraction degrades for a non-quota reason (retired model, bad
    # key), the per-paper warning must name it — not "LLM quota exhausted".
    paper = make_paper("9")
    meta = make_insight("9")
    meta.is_metadata_only = True
    doc = {"paper_id": "9", "text": "t", "sections": []}
    with (
        patch.object(nodes, "extract_insights", AsyncMock(return_value=meta)),
        patch.object(
            nodes,
            "last_llm_error",
            return_value="BadRequestError: model `x` has been decommissioned",
        ),
        patch.object(nodes, "is_llm_degraded", return_value=True),
    ):
        out = await nodes.extract_node(
            {**initial_state("RAG"), "selected_papers": [paper], "documents": [doc]}
        )
    assert any("decommissioned" in e for e in out["errors"])
    assert not any("LLM quota exhausted; metadata summary used" in e for e in out["errors"])
