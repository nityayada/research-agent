"""Unit tests for the standalone architecture-graph call.

The graph was moved out of the ~20-field extraction call because the model
spends its budget on prose: measured on 1706.03762 the combined call returned 5
nodes where the figure's own OCR names 9, and never once cited the figure. These
tests pin the two properties that make the split safe — the dedicated call never
breaks a paper that already validated, and it never escapes to a real provider.
"""

from unittest.mock import AsyncMock, patch

import pytest

from research_agent.config.settings import settings
from research_agent.extraction import graph_extractor as ge
from research_agent.extraction import paper_extractor as pe
from research_agent.models.schemas import ArchitectureGraph, PaperMetadata

ATTENTION_SOURCE = (
    "The encoder is composed of a stack of N=6 identical layers. "
    "Each layer has two sub-layers. "
    "The output of each layer is passed to the next layer. "
    "The decoder is likewise composed of a stack of N=6 identical layers. "
    "The decoder inserts a third sub-layer, which performs multi-head attention "
    "over the output of the encoder stack."
)

ATTENTION_FIGURE = {
    "figure_key": "figure_1",
    "figure_number": 1,
    "page": 3,
    "caption": "Figure 1: The Transformer - model architecture.",
    "source_kind": "raster",
    "text_text": "",
    "ocr_text": "Output\nAdd & Norm\nFeed Forward\nMulti-Head Attention\nEmbedding",
    "ocr_status": "ok",
}


def _paper() -> PaperMetadata:
    return PaperMetadata(
        paper_id="1706.03762",
        title="Attention Is All You Need",
        authors=["A"],
        abstract="abs",
        published_date="2017-06-12",
    )


def _graph_payload(node_names: list[str], edges: list[dict] | None = None) -> dict:
    return {
        "type": "Transformer",
        "groups": ["Encoder", "Decoder"],
        "partial": False,
        "notes": [],
        "nodes": [
            {
                "id": name.lower().replace(" ", "_"),
                "name": name,
                "typology": "other",
                "quote": "The encoder is composed of a stack of N=6 identical layers.",
                "source_type": "full_text",
            }
            for name in node_names
        ],
        "edges": edges or [],
    }


# --------------------------------------------------------------------------
# Budget: the whole point of the split is more paper per request
# --------------------------------------------------------------------------


def test_graph_request_carries_more_paper_than_the_field_call():
    """The graph prompt and schema are a fraction of the extraction ones, so the
    same per-request budget leaves room for substantially more paper text."""
    assert ge.graph_request_overhead_chars() < pe.extraction_request_overhead_chars()
    assert ge.graph_digest_budget() > pe.extraction_digest_budget() * 1.5


def test_graph_digest_budget_fits_one_request():
    budget = ge.graph_digest_budget()
    assert budget >= 4000
    assert budget + ge.graph_request_overhead_chars() <= settings.LLM_EXTRACTION_REQUEST_CHAR_BUDGET


def test_graph_figure_labels_count_against_the_graph_budget():
    assert ge.graph_request_overhead_chars([ATTENTION_FIGURE]) > ge.graph_request_overhead_chars(None)
    assert ge.graph_digest_budget([ATTENTION_FIGURE]) < ge.graph_digest_budget(None)


def test_graph_shrink_trims_only_the_excess():
    budget = ge.graph_digest_budget([])
    text = "PAPERWORD" * ((budget + 5000) // len("PAPERWORD"))
    shrunk = ge._shrink_for_request(text, "T", "full_text", None)
    assert shrunk[0]["content"].count("PAPERWORD") == budget // len("PAPERWORD")


# --------------------------------------------------------------------------
# The call itself
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_graph_call_uses_the_injected_router():
    """The call must share the paper's chain and quota, and must never construct
    its own router — a second one would carry its own circuit state."""
    router = AsyncMock()
    router.complete_json = AsyncMock(
        return_value=(_graph_payload(["Encoder"]), {"provider": "groq", "model": "m"})
    )
    with patch("research_agent.extraction.graph_extractor.get_router") as factory:
        raw, prov = await ge.extract_architecture_graph(_paper(), ATTENTION_SOURCE, router=router)
    factory.assert_not_called()
    assert raw is not None and raw["type"] == "Transformer"
    assert prov["model"] == "m"
    assert router.complete_json.call_args.kwargs["stage"] == "graph"


@pytest.mark.asyncio
async def test_graph_call_returns_none_instead_of_raising():
    """A graph is an enrichment. A transport, quota or schema failure must come
    back as "no graph", never as an exception that unwinds the paper."""
    router = AsyncMock()
    router.complete_json = AsyncMock(side_effect=RuntimeError("quota exhausted"))
    raw, prov = await ge.extract_architecture_graph(_paper(), ATTENTION_SOURCE, router=router)
    assert raw is None
    assert prov == {}


@pytest.mark.asyncio
async def test_graph_call_rejects_a_non_object_payload():
    router = AsyncMock()
    router.complete_json = AsyncMock(return_value=([1, 2, 3], {"provider": "groq", "model": "m"}))
    raw, _ = await ge.extract_architecture_graph(_paper(), ATTENTION_SOURCE, router=router)
    assert raw is None


@pytest.mark.asyncio
async def test_graph_prompt_tells_the_model_to_use_figure_labels_as_a_source():
    router = AsyncMock()
    router.complete_json = AsyncMock(
        return_value=(_graph_payload(["Encoder"]), {"provider": "groq", "model": "m"})
    )
    await ge.extract_architecture_graph(
        _paper(), ATTENTION_SOURCE, figures=[ATTENTION_FIGURE], router=router
    )
    prompt = router.complete_json.call_args.args[0][0]["content"]
    assert "figure_1" in prompt
    assert "Add & Norm" in prompt
    # the evidence rule must survive into the focused call
    assert "never license an edge" in prompt
    assert "N=6" in prompt or "repeat_count" in prompt


# --------------------------------------------------------------------------
# Merge policy in paper_extractor
# --------------------------------------------------------------------------


def _insight_with(nodes: int, edges: int) -> object:
    payload = {
        "type": "Transformer",
        "groups": [],
        "partial": False,
        "notes": [],
        "nodes": [
            {
                "id": f"n{i}",
                "name": f"Component {i}",
                "typology": "other",
                "quote": "The encoder is composed of a stack of N=6 identical layers.",
                "source_type": "full_text",
            }
            for i in range(nodes)
        ],
        "edges": [
            {
                "source": f"n{i}",
                "target": f"n{i + 1}",
                "relationship": "data_flow",
                "quote": "The output of each layer is passed to the next layer.",
            }
            for i in range(edges)
        ],
    }
    graph = pe._parse_graph(payload)
    from research_agent.models.schemas import PaperInsight

    insight = PaperInsight(paper_id="p", title="T")
    insight.architecture_graph = graph
    return insight


@pytest.mark.asyncio
async def test_richer_dedicated_graph_replaces_the_in_call_graph():
    """The whole point: the dedicated call sees more paper in its budget, so it
    should normally return the better graph."""
    incumbent = _insight_with(5, 1)
    router = AsyncMock()
    router.complete_json = AsyncMock(
        return_value=(_graph_payload([f"Block {i}" for i in range(9)]), {"model": "m"})
    )
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=router):
        out = await pe._attach_standalone_graph(
            _paper(), incumbent, ATTENTION_SOURCE, "full_text", None, router=router
        )
    assert out.architecture_graph is not None
    assert len(out.architecture_graph.nodes) == 9


@pytest.mark.asyncio
async def test_thinner_dedicated_graph_does_not_displace_a_better_one():
    """Edges are worth more than nodes: a graph of many trivially-supported
    blocks must not displace one that actually states the wiring."""
    incumbent = _insight_with(3, 6)
    router = AsyncMock()
    router.complete_json = AsyncMock(
        return_value=(_graph_payload(["Only One Block"]), {"model": "m"})
    )
    out = await pe._attach_standalone_graph(
        _paper(), incumbent, ATTENTION_SOURCE, "full_text", None, router=router
    )
    assert out is incumbent


@pytest.mark.asyncio
async def test_graph_call_failure_keeps_the_in_call_graph():
    incumbent = _insight_with(4, 2)
    router = AsyncMock()
    router.complete_json = AsyncMock(side_effect=RuntimeError("upstream 503"))
    out = await pe._attach_standalone_graph(
        _paper(), incumbent, ATTENTION_SOURCE, "full_text", None, router=router
    )
    assert out is incumbent
    assert len(out.architecture_graph.nodes) == 4


@pytest.mark.asyncio
async def test_graph_of_unverifiable_nodes_leaves_the_paper_without_a_graph():
    """Nothing grounded survived, so no graph is the honest answer — the prose
    architecture field still renders."""
    from research_agent.models.schemas import PaperInsight

    payload = {
        "type": "Transformer",
        "groups": [],
        "partial": False,
        "notes": [],
        "nodes": [
            {
                "id": "ghost",
                "name": "Quantum Kernel Router",
                "typology": "other",
                "quote": "a span that appears nowhere in this paper",
                "source_type": "full_text",
            }
        ],
        "edges": [],
    }
    router = AsyncMock()
    router.complete_json = AsyncMock(return_value=(payload, {"model": "m"}))
    insight = PaperInsight(paper_id="p", title="T")
    out = await pe._attach_standalone_graph(
        _paper(), insight, ATTENTION_SOURCE, "full_text", None, router=router
    )
    assert out.architecture_graph is None
    # the rest of the insight is untouched
    assert out.paper_id == "p"


@pytest.mark.asyncio
async def test_graph_call_cannot_fail_the_papers_other_fields():
    """The end-to-end contract: even with the graph call exploding, the paper
    still comes back ANALYSIS_COMPLETE with its analysis fields intact."""
    from research_agent.extraction.paper_extractor import extract_insights

    field_payload = {
        "problem": "p",
        "research_question": "q",
        "key_idea": "k",
        "method": "m",
        "architecture": "a transformer stack",
        "datasets": [],
        "baselines": [],
        "metrics": [],
        "results": [],
        "main_contribution": [],
        "limitations": [],
        "assumptions": [],
        "evaluation_summary": "",
        "research_area": [],
        "related_concepts": [],
        "paper_role": "application",
        "evidence": [
            {
                "claim": "c",
                "field": "method",
                "section": "Introduction",
                "page": 1,
                "chunk_id": "1:p1:0",
                "quote": "The encoder is composed of a stack of N=6 identical layers.",
            }
        ],
    }

    async def fake(*args, **kwargs):
        if kwargs.get("stage") == "graph":
            raise RuntimeError("vision provider exploded")
        return field_payload, {"provider": "groq", "model": "m", "attempts": 1}

    router = AsyncMock()
    router.complete_json = fake
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=router):
        insight = await extract_insights(_paper(), ATTENTION_SOURCE)
    assert insight.method == "m"
    assert insight.evidence


def test_apply_graph_prunes_an_unsupported_edge_and_says_so():
    """The evidence rules are unchanged by the split: an edge the paper does not
    state is still dropped, and the graph still admits it is partial."""
    graph = pe._parse_graph(
        {
            "type": "Transformer",
            "groups": [],
            "partial": False,
            "notes": [],
            "nodes": [
                {
                    "id": "enc",
                    "name": "Encoder",
                    "typology": "encoder",
                    "quote": "The encoder is composed of a stack of N=6 identical layers.",
                    "source_type": "full_text",
                },
                {
                    "id": "dec",
                    "name": "Decoder",
                    "typology": "decoder",
                    "quote": "The decoder is likewise composed of a stack of N=6 identical layers.",
                    "source_type": "full_text",
                },
            ],
            "edges": [
                {
                    "source": "enc",
                    "target": "dec",
                    "relationship": "data_flow",
                    "quote": "a connection this paper never states",
                }
            ],
        }
    )
    from research_agent.models.schemas import PaperInsight

    insight = PaperInsight(paper_id="p", title="T")
    ge.apply_graph(insight, graph, ATTENTION_SOURCE, None)
    result: ArchitectureGraph | None = insight.architecture_graph
    assert result is not None
    assert result.edges == []
    assert result.partial is True
    assert any("connection" in note for note in result.notes)
