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
    with patch.object(nodes, "expand_queries", AsyncMock(return_value=["q1", "q2"])):
        out = await nodes.expand_queries_node(initial_state("RAG"))
    assert out == {"expanded_queries": ["q1", "q2"]}


@pytest.mark.asyncio
async def test_expand_queries_node_falls_back_to_topic():
    with patch.object(nodes, "expand_queries", AsyncMock(side_effect=RuntimeError("llm down"))):
        out = await nodes.expand_queries_node(initial_state("RAG"))
    assert out["expanded_queries"] == ["RAG"]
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


@pytest.mark.asyncio
async def test_rank_node():
    papers = [make_paper("1")]
    with patch.object(nodes, "rank_papers", AsyncMock(return_value=papers)):
        out = await nodes.rank_node({**initial_state("RAG"), "candidate_papers": papers})
    assert out["selected_papers"] == papers
    assert out["run_metadata"]["selected_count"] == 1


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
        patch.object(nodes, "expand_queries", AsyncMock(return_value=["q1"])),
        patch.object(
            nodes,
            "search_many",
            AsyncMock(return_value={"papers": papers, "raw_count": 1, "errors": []}),
        ),
        patch.object(nodes, "deduplicate", return_value=(papers, 0)),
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
    assert final["expanded_queries"] == ["q1"]
    assert [p.paper_id for p in final["selected_papers"]] == ["1"]
    assert [i.paper_id for i in final["paper_insights"]] == ["1"]
    assert final["research_landscape"]["topic"] == "RAG"
    assert final["research_landscape"]["key_papers"][0]["paper_id"] == "1"


def test_build_graph_compiles():
    assert build_graph() is not None
