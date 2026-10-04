"""Unit tests for figure evidence and the architecture graph.

The load-bearing property under test is the asymmetry between a component and a
connection: a drawn block label is real evidence that the block exists, and no
evidence at all that it feeds anything in particular. Every test here exists to
keep that line from blurring.
"""

import pytest
from sqlalchemy import text

from research_agent.extraction.paper_extractor import (
    _build_insight,
    _drop_unverified_evidence,
    _parse_graph,
    _validate_and_prune,
    validate_insights,
    vision_only_nodes,
)
from research_agent.models.schemas import (
    ArchitectureGraph,
    ArchitectureNode,
    ArchitectureTypology,
    EvidenceSourceType,
    PaperInsight,
    PaperMetadata,
    VerificationSource,
    VerificationStatus,
)
from research_agent.storage import db as store


@pytest.fixture(autouse=True)
def _tmp_db(tmp_path, monkeypatch):
    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    store.init_db()


# The components a reader sees drawn in the paper's Figure 1, as stored after
# OCR cleanup. The text layer genuinely does not contain any of these.
ATTENTION_OCR = (
    "Output\nProbabilities\nAdd & Norm\nFeed Forward\nMulti-Head Attention\n"
    "Add & Norm Masked\nMasked Multi-Head Attention\nPositional Encoding\n"
    "Embedding\nInputs Outputs"
)
ATTENTION_TEXT = (
    "The Transformer is stacked with N = 6 identical layers. "
    "The encoder is composed of a stack of N = 6 identical layers. "
    "Each layer has two sub-layers. "
    "We employ residual connections around each of the two sub-layers. "
    "Layer normalization is applied to the output of each sub-layer. "
    "The decoder is also composed of a stack of N = 6 identical layers. "
    "In the decoder, a multi-head self-attention sub-layer is followed by a "
    "multi-head attention sub-layer over the output of the encoder stack. "
    "The position information is calculated using sinusoidal functions. "
    "The output of the linear transformation and softmax is the predicted next-token distribution."
)


def _figure(key: str = "figure_1", **overrides) -> dict:
    """A stored figure row as the extraction context receives it."""
    figure = {
        "figure_key": key,
        "figure_number": 1,
        "page": 3,
        "caption": "Figure 1: The Transformer - model architecture.",
        "source_kind": "raster",
        "bbox": [79.0, 62.0, 528.0, 460.0],
        "text_text": "",
        "ocr_text": ATTENTION_OCR,
        "ocr_status": "ok",
        "ocr_engine": "tesseract",
    }
    figure.update(overrides)
    return figure


def _paper(paper_id="1706.03762", title="Attention Is All You Need") -> PaperMetadata:
    return PaperMetadata(
        paper_id=paper_id,
        title=title,
        authors=["A"],
        abstract="abstract",
        published_date="2017-06-12",
    )


def _insight(result: dict) -> PaperInsight:
    base = {
        "problem": "p",
        "research_question": "q",
        "key_idea": "i",
        "method": "m",
        "architecture": "a",
        "evidence": [{"claim": "A claim.", "quote": "N = 6 identical layers"}],
    }
    return _build_insight(_paper(), {**base, **result}, {}, scope="full_text")


# --------------------------------------------------------------------------
# Parsing: structure is pruned, truth is not decided here
# --------------------------------------------------------------------------


def test_parse_graph_keeps_well_formed_graph():
    graph = _parse_graph(
        {
            "type": "encoder-decoder transformer",
            "groups": ["Encoder", "Decoder"],
            "partial": True,
            "notes": ["residual wiring not stated"],
            "nodes": [
                {"id": "enc", "name": "Encoder", "typology": "encoder", "group": "Encoder"},
                {"id": "attn", "name": "Multi-Head Attention", "typology": "attention"},
            ],
            "edges": [
                {
                    "source": "enc",
                    "target": "attn",
                    "relationship": "contains",
                    "quote": "Each layer has two sub-layers.",
                }
            ],
        }
    )
    assert graph is not None
    assert [n.id for n in graph.nodes] == ["enc", "attn"]
    assert len(graph.edges) == 1
    assert graph.edges[0].id == "enc__contains__attn"
    assert graph.partial is True


def test_parse_graph_drops_edge_to_missing_node():
    """An edge pointing at a node that was not returned is a claim about
    something absent, so it is dropped rather than left dangling."""
    graph = _parse_graph(
        {
            "nodes": [{"id": "enc", "name": "Encoder"}],
            "edges": [{"source": "enc", "target": "ghost", "relationship": "contains"}],
        }
    )
    assert graph is not None
    assert graph.edges == []


def test_parse_graph_rejects_self_loop_and_duplicate():
    graph = _parse_graph(
        {
            "nodes": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
            "edges": [
                {"source": "a", "target": "a", "relationship": "contains"},
                {"source": "a", "target": "b", "relationship": "data_flow"},
                {"source": "a", "target": "b", "relationship": "data_flow"},
            ],
        }
    )
    assert graph is not None
    assert len(graph.edges) == 1


def test_parse_graph_normalises_ids_and_coerces_unknown_values():
    graph = _parse_graph(
        {
            "nodes": [
                {"id": "Multi-Head Attention", "name": "MHA", "typology": "not-a-type"},
                {"id": "enc", "name": "Encoder", "repeat_count": "six"},
            ],
            "edges": [],
        }
    )
    assert graph is not None
    assert [n.id for n in graph.nodes] == ["multi_head_attention", "enc"]
    assert graph.nodes[0].typology is ArchitectureTypology.OTHER
    # "six" is prose, not a count: a repeat count is never guessed.
    assert graph.nodes[1].repeat_count is None


def test_parse_graph_accepts_real_repeat_count():
    graph = _parse_graph(
        {
            "nodes": [{"id": "enc", "name": "Encoder", "repeat_count": 6}],
            "edges": [],
        }
    )
    assert graph is not None
    assert graph.nodes[0].repeat_count == 6


def test_parse_graph_never_grants_component_verified_to_the_model():
    """The model may claim any status, but only the validator may award the
    strongest one. Accepting the model's self-assessment would make the whole
    evidence chain decorative."""
    graph = _parse_graph(
        {
            "nodes": [
                {
                    "id": "enc",
                    "name": "Encoder",
                    "source_type": "figure_ocr",
                    "verification_status": "component_verified",
                }
            ],
            "edges": [],
        }
    )
    assert graph is not None
    assert graph.nodes[0].verification_status is VerificationStatus.INFERRED


def test_parse_graph_returns_none_without_nodes():
    assert _parse_graph({"nodes": [], "edges": []}) is None
    assert _parse_graph(None) is None
    assert _parse_graph({"nodes": "nope", "edges": []}) is None


# --------------------------------------------------------------------------
# The core asymmetry: figures verify components, never connections
# --------------------------------------------------------------------------


def test_figure_ocr_node_is_component_verified_from_stored_ocr():
    insight = _insight(
        {
            "architecture_graph": {
                "nodes": [
                    {
                        "id": "ffn",
                        "name": "Feed Forward",
                        "typology": "feedforward",
                        "source_type": "figure_ocr",
                        "figure_id": "figure_1",
                        "quote": "Feed Forward",
                    }
                ],
                "edges": [],
            }
        }
    )
    problems = validate_insights(insight, source_text=ATTENTION_TEXT, figures=[_figure()])
    assert problems == []
    node = insight.architecture_graph.nodes[0]
    # The block is demonstrably drawn, but the paper never states what feeds it.
    assert node.verification_status is VerificationStatus.COMPONENT_VERIFIED
    assert node.source_type is EvidenceSourceType.FIGURE_OCR


def test_figure_ocr_node_whose_label_is_absent_is_unknown():
    """A label the stored OCR does not contain is a fabrication, even when the
    model produced a plausible-looking figure_id."""
    insight = _insight(
        {
            "architecture_graph": {
                "nodes": [
                    {
                        "id": "x",
                        "name": "Sparse Gated MoE",
                        "source_type": "figure_ocr",
                        "figure_id": "figure_1",
                        "quote": "Sparse Gated MoE",
                    }
                ],
                "edges": [],
            }
        }
    )
    problems = validate_insights(insight, source_text=ATTENTION_TEXT, figures=[_figure()])
    assert any("Unverified architecture node" in p for p in problems)
    assert insight.architecture_graph.nodes[0].verification_status is VerificationStatus.UNKNOWN


def test_figure_ocr_node_needs_a_known_figure():
    insight = _insight(
        {
            "architecture_graph": {
                "nodes": [
                    {
                        "id": "x",
                        "name": "Feed Forward",
                        "source_type": "figure_ocr",
                        "figure_id": "figure_99",
                        "quote": "Feed Forward",
                    }
                ],
                "edges": [],
            }
        }
    )
    problems = validate_insights(insight, source_text=ATTENTION_TEXT, figures=[_figure()])
    assert any("unknown figure figure_99" in p for p in problems)


def test_edge_between_two_ocr_nodes_is_never_verified():
    """Both endpoints are provably drawn. Nothing states the connection, so the
    edge must not be treated as established — this is the failure mode a naive
    "OCR found the diagram, so trust the diagram" implementation gets wrong."""
    insight = _insight(
        {
            "architecture_graph": {
                "nodes": [
                    {
                        "id": "emb",
                        "name": "Embedding",
                        "source_type": "figure_ocr",
                        "figure_id": "figure_1",
                        "quote": "Embedding",
                    },
                    {
                        "id": "ffn",
                        "name": "Feed Forward",
                        "source_type": "figure_ocr",
                        "figure_id": "figure_1",
                        "quote": "Feed Forward",
                    },
                ],
                "edges": [
                    {
                        "source": "emb",
                        "target": "ffn",
                        "relationship": "data_flow",
                        "source_type": "figure_ocr",
                        "figure_id": "figure_1",
                        "quote": "Feed Forward",
                    }
                ],
            }
        }
    )
    problems = validate_insights(insight, source_text=ATTENTION_TEXT, figures=[_figure()])
    assert any("Unverified architecture edge" in p for p in problems)
    graph = insight.architecture_graph
    assert all(n.verification_status is VerificationStatus.COMPONENT_VERIFIED for n in graph.nodes)
    assert graph.edges[0].verification_status is VerificationStatus.INFERRED


def test_edge_stated_in_paper_text_is_text_supported():
    insight = _insight(
        {
            "architecture_graph": {
                "nodes": [
                    {"id": "enc", "name": "Encoder", "quote": "The encoder is composed"},
                    {"id": "layer", "name": "Layer", "quote": "identical layers"},
                ],
                "edges": [
                    {
                        "source": "enc",
                        "target": "layer",
                        "relationship": "contains",
                        "quote": "The encoder is composed of a stack of N = 6 identical layers.",
                    }
                ],
            }
        }
    )
    problems = validate_insights(insight, source_text=ATTENTION_TEXT, figures=[_figure()])
    assert problems == []
    graph = insight.architecture_graph
    assert all(n.verification_status is VerificationStatus.TEXT_SUPPORTED for n in graph.nodes)
    assert graph.edges[0].verification_status is VerificationStatus.TEXT_SUPPORTED


def test_text_node_outranks_figure_node_when_both_cover_it():
    """A name the paper text states outright is stronger than the same name read
    off a diagram, and must be reported as the stronger claim."""
    insight = _insight(
        {
            "architecture_graph": {
                "nodes": [
                    {
                        "id": "enc",
                        "name": "Encoder",
                        "source_type": "full_text",
                        "quote": "The encoder is composed of a stack",
                    }
                ],
                "edges": [],
            }
        }
    )
    validate_insights(insight, source_text=ATTENTION_TEXT, figures=[_figure()])
    assert insight.architecture_graph.nodes[0].verification_status is (
        VerificationStatus.TEXT_SUPPORTED
    )


def test_graph_with_unverifiable_quote_is_still_inferred_not_dropped_pre_validation():
    insight = _insight(
        {
            "architecture_graph": {
                "nodes": [
                    {"id": "enc", "name": "Encoder", "quote": "not anywhere in the paper"},
                ],
                "edges": [],
            }
        }
    )
    problems = validate_insights(insight, source_text=ATTENTION_TEXT)
    assert any("Unverified architecture node" in p for p in problems)


# --------------------------------------------------------------------------
# Pruning: unsupported structure is removed, and the omission is stated
# --------------------------------------------------------------------------


def test_prune_drops_unsupported_edge_and_marks_graph_partial():
    insight = _insight(
        {
            "architecture_graph": {
                "type": "transformer",
                "nodes": [
                    {"id": "emb", "name": "Embedding", "quote": "The output of the linear"},
                    {"id": "ffn", "name": "Feed Forward", "quote": "Feed Forward"},
                ],
                "edges": [
                    {
                        "source": "emb",
                        "target": "ffn",
                        "relationship": "data_flow",
                        "quote": "emb feeds the ffn somehow",
                    }
                ],
            }
        }
    )
    pruned = _drop_unverified_evidence(
        insight, ATTENTION_TEXT, [_figure()]
    )
    graph = pruned.architecture_graph
    assert graph is not None
    assert graph.edges == []
    assert graph.partial is True
    assert any("connection" in note for note in graph.notes)
    assert validate_insights(pruned, source_text=ATTENTION_TEXT, figures=[_figure()]) == []


def test_prune_keeps_figure_backed_node_and_verified_edge():
    insight = _insight(
        {
            "architecture_graph": {
                "nodes": [
                    {
                        "id": "enc",
                        "name": "Encoder",
                        "source_type": "figure_ocr",
                        "figure_id": "figure_1",
                        "quote": "Inputs Outputs",
                    }
                ],
                "edges": [],
            }
        }
    )
    pruned = _drop_unverified_evidence(insight, ATTENTION_TEXT, [_figure()])
    assert pruned.architecture_graph is not None
    assert [n.id for n in pruned.architecture_graph.nodes] == ["enc"]
    assert validate_insights(pruned, source_text=ATTENTION_TEXT, figures=[_figure()]) == []


def test_prune_drops_node_when_no_source_supports_it():
    insight = _insight(
        {
            "architecture_graph": {
                "nodes": [
                    {"id": "moe", "name": "Mixture of Experts", "quote": "gated experts"},
                ],
                "edges": [],
            }
        }
    )
    pruned = _drop_unverified_evidence(insight, ATTENTION_TEXT, [_figure()])
    # Nothing in this paper's text or figures mentions a MoE, so the node goes
    # and the graph with it: an empty node list is not a graph.
    assert pruned.architecture_graph is None


def test_prune_drops_graph_entirely_when_nothing_survives():
    insight = _insight(
        {
            "architecture_graph": {
                "nodes": [{"id": "a", "name": "A", "quote": "a quote from nowhere"}],
                "edges": [],
            }
        }
    )
    pruned = _drop_unverified_evidence(insight, "short unrelated text", [])
    assert pruned.architecture_graph is None
    # The prose architecture field is untouched: it remains the honest answer.
    assert pruned.architecture == "a"


def test_prune_strips_groups_with_no_surviving_nodes():
    insight = _insight(
        {
            "architecture_graph": {
                "groups": ["Encoder", "Decoder"],
                "nodes": [
                    {"id": "enc", "name": "Encoder", "group": "Encoder", "quote": "encoder"},
                    {"id": "dec", "name": "Decoder", "group": "Decoder", "quote": "zzz"},
                ],
                "edges": [],
            }
        }
    )
    pruned = _drop_unverified_evidence(insight, "an encoder is here", [])
    assert pruned.architecture_graph is not None
    assert pruned.architecture_graph.groups == ["Encoder"]


# --------------------------------------------------------------------------
# Component-level figure provenance
# --------------------------------------------------------------------------


def test_figure_sourced_component_keeps_its_quote_when_ocr_contains_it():
    insight = _insight(
        {
            "architecture_components": [
                {
                    "name": "Feed Forward",
                    "typology": "feedforward",
                    "role": "transforms each position",
                    "quote": "Feed Forward",
                    "source_type": "figure_ocr",
                    "figure_id": "figure_1",
                }
            ]
        }
    )
    problems = validate_insights(insight, source_text=ATTENTION_TEXT, figures=[_figure()])
    assert problems == []
    assert insight.architecture_components[0].quote == "Feed Forward"


def test_figure_sourced_component_is_dropped_when_label_not_in_ocr():
    """Unlike a text quote (which is cleared but keeps the component), a
    figure claim that the stored OCR contradicts is removed entirely: nothing
    about it is established."""
    insight = _insight(
        {
            "architecture_components": [
                {
                    "name": "Quantum Kernel",
                    "typology": "other",
                    "role": "encodes",
                    "quote": "Quantum Kernel",
                    "source_type": "figure_ocr",
                    "figure_id": "figure_1",
                }
            ]
        }
    )
    problems = validate_insights(insight, source_text=ATTENTION_TEXT, figures=[_figure()])
    assert any("Unverified architecture component" in p for p in problems)
    pruned = _drop_unverified_evidence(insight, ATTENTION_TEXT, [_figure()])
    assert pruned.architecture_components == []


def test_component_chunk_id_is_retained():
    """The prompt has always asked for a component's chunk; version 3 actually
    stores it, closing a silent-discard bug."""
    insight = _insight(
        {
            "architecture_components": [
                {
                    "name": "Encoder",
                    "typology": "encoder",
                    "role": "encodes",
                    "quote": "The encoder is composed",
                    "chunk_id": "1706.03762:p3:12",
                }
            ]
        }
    )
    assert insight.architecture_components[0].chunk_id == "1706.03762:p3:12"
    assert validate_insights(insight, source_text=ATTENTION_TEXT) == []


# --------------------------------------------------------------------------
# _validate_and_prune: unsupported claims are pruned, not repaired
# --------------------------------------------------------------------------


def test_validate_and_prune_resolves_to_no_problems_on_figure_only_graph():
    """The realistic Attention-paper case: components are figure-backed, the
    paper states most connections but not all. The paper must analyze
    successfully, with the diagram honestly marked partial."""
    insight = _insight(
        {
            "architecture_graph": {
                "type": "encoder-decoder transformer",
                "groups": ["Encoder", "Decoder"],
                "nodes": [
                    {
                        "id": "ffn",
                        "name": "Feed Forward",
                        "typology": "feedforward",
                        "source_type": "figure_ocr",
                        "figure_id": "figure_1",
                        "quote": "Feed Forward",
                    },
                    {
                        "id": "pos",
                        "name": "Positional Encoding",
                        "typology": "positional_encoding",
                        "source_type": "figure_ocr",
                        "figure_id": "figure_1",
                        "quote": "Positional Encoding",
                    },
                    {
                        "id": "selfattn",
                        "name": "Masked Multi-Head Attention",
                        "typology": "attention",
                        "repeat_count": 6,
                        "source_type": "figure_ocr",
                        "figure_id": "figure_1",
                        "quote": "Masked Multi-Head Attention",
                    },
                    {
                        "id": "enc",
                        "name": "Encoder",
                        "typology": "encoder",
                        "repeat_count": 6,
                        "quote": "The encoder is composed of a stack of N = 6 identical layers.",
                    },
                ],
                "edges": [
                    {
                        "source": "enc",
                        "target": "selfattn",
                        "relationship": "contains",
                        "quote": "Each layer has two sub-layers.",
                    },
                    {
                        "source": "selfattn",
                        "target": "ffn",
                        "relationship": "data_flow",
                        "quote": "the decoder feeds its output through an attention layer",
                    },
                ],
            }
        }
    )
    pruned, problems = _validate_and_prune(insight, ATTENTION_TEXT, [_figure()])
    assert problems == []
    graph = pruned.architecture_graph
    assert graph is not None
    assert len(graph.nodes) == 4
    # Only the self-attention sublayer had its connection stated.
    assert len(graph.edges) == 1
    assert graph.partial is True
    assert graph.nodes[2].repeat_count == 6
    statuses = {n.id: n.verification_status for n in graph.nodes}
    assert statuses["ffn"] is VerificationStatus.COMPONENT_VERIFIED
    assert statuses["enc"] is VerificationStatus.TEXT_SUPPORTED


# --------------------------------------------------------------------------
# Storage round trip
# --------------------------------------------------------------------------


def test_graph_round_trips_through_storage():
    insight = _insight(
        {
            "architecture_graph": {
                "type": "transformer",
                "groups": ["Encoder"],
                "notes": ["wiring partial"],
                "partial": True,
                "nodes": [
                    {
                        "id": "ffn",
                        "name": "Feed Forward",
                        "typology": "feedforward",
                        "group": "Encoder",
                        "repeat_count": 2,
                        "source_type": "figure_ocr",
                        "verification_status": "component_verified",
                        "quote": "Feed Forward",
                        "figure_id": "figure_1",
                    }
                ],
                "edges": [],
            }
        }
    )
    # The validator's verdict is what must survive storage, not the model's
    # self-assessment, so validate before saving the way the pipeline does.
    assert validate_insights(insight, source_text=ATTENTION_TEXT, figures=[_figure()]) == []
    with store.session_scope() as session:
        store.save_analysis(session, insight)
    with store.session_scope() as session:
        loaded = store.load_analysis(session, "1706.03762")
    assert loaded is not None
    graph = loaded.architecture_graph
    assert graph is not None
    assert graph.type == "transformer"
    assert graph.groups == ["Encoder"]
    assert graph.partial is True
    node = graph.nodes[0]
    assert node.id == "ffn"
    assert node.repeat_count == 2
    assert node.source_type is EvidenceSourceType.FIGURE_OCR
    assert node.verification_status is VerificationStatus.COMPONENT_VERIFIED
    assert node.figure_id == "figure_1"


def test_analysis_without_graph_loads_as_none(tmp_path):
    """Older rows have no graph column value; "no graph" must load as None so
    the frontend falls back to the prose architecture instead of drawing an
    empty canvas."""
    insight = _insight({})
    with store.session_scope() as session:
        store.save_analysis(session, insight)
    with store.session_scope() as session:
        session.execute(text("UPDATE paper_insights SET architecture_graph = NULL WHERE paper_id = :p"), {"p": "1706.03762"})
    with store.session_scope() as session:
        loaded = store.load_analysis(session, "1706.03762")
    assert loaded is not None
    assert loaded.architecture_graph is None
    assert loaded.architecture == "a"


# --------------------------------------------------------------------------
# What a figure can actually establish
# --------------------------------------------------------------------------

ATTN_FIGURE = {
    "figure_key": "figure_1",
    "page": 3,
    "caption": "Figure 1: The Transformer - model architecture.",
    "source_kind": "raster",
    # "Multi- Head" is how Tesseract reads the drawn label; the paper's prose
    # says "multi-head".
    "ocr_text": "Output\nAdd & Norm\nFeed Forward\nMulti- Head\nAttention\nEmbedding",
    "text_text": "",
    "ocr_status": "ok",
}


def test_drawn_label_verifies_a_node_even_when_the_quote_is_prose():
    """A figure proves a block is *drawn*. When the model attaches a sentence
    from the surrounding discussion as the quote, the node is still real and
    dropping it would lose a component over a cosmetic mismatch."""
    from research_agent.extraction.figure_context import figure_by_key
    from research_agent.extraction.paper_extractor import _check_figure_claim, _figure_ocr_texts

    index = figure_by_key([ATTN_FIGURE])
    texts = _figure_ocr_texts([ATTN_FIGURE])
    error = _check_figure_claim(
        "we found it beneficial to linearly project the queries, keys and values",
        "figure_1",
        index,
        texts,
        name="Multi-Head Attention",
    )
    assert error is None


def test_hyphenated_drawn_label_still_matches_the_prose_spelling():
    from research_agent.extraction.figure_context import figure_by_key
    from research_agent.extraction.paper_extractor import _check_figure_claim, _figure_ocr_texts

    index = figure_by_key([ATTN_FIGURE])
    texts = _figure_ocr_texts([ATTN_FIGURE])
    assert _check_figure_claim(None, "figure_1", index, texts, name="Multi-Head Attention") is None
    assert _check_figure_claim(None, "figure_1", index, texts, name="feed forward") is None


def test_a_name_in_neither_the_figure_nor_a_quote_is_still_rejected():
    """The name check must not become an escape hatch: a block that is in
    neither the figure's labels nor its caption is a fabrication."""
    from research_agent.extraction.figure_context import figure_by_key
    from research_agent.extraction.paper_extractor import _check_figure_claim, _figure_ocr_texts

    index = figure_by_key([ATTN_FIGURE])
    texts = _figure_ocr_texts([ATTN_FIGURE])
    assert _check_figure_claim("Sparse Gated MoE", "figure_1", index, texts, name="Sparse Gated MoE")


def test_a_caption_sourced_claim_is_verified_against_the_caption():
    """A claim the paper's own caption words is supported by that caption, not
    only by the raster labels."""
    from research_agent.extraction.figure_context import figure_by_key
    from research_agent.extraction.paper_extractor import _check_figure_claim, _figure_ocr_texts

    figure = dict(ATTN_FIGURE, ocr_text="", caption="Figure 4: The sparse expert router.")
    index = figure_by_key([figure])
    texts = _figure_ocr_texts([figure])
    assert _check_figure_claim("The sparse expert router", "figure_1", index, texts, name="Sparse Expert Router") is None


# --------------------------------------------------------------------------
# Provenance: which source actually held the label
# --------------------------------------------------------------------------


def _validate(nodes, figures, text=""):
    """Run the graph validator the way the extractor does."""
    from research_agent.extraction.figure_context import figure_by_key
    from research_agent.extraction.paper_extractor import (
        _figure_ocr_texts,
        _figure_source_texts,
        _validate_graph,
    )

    graph = ArchitectureGraph(nodes=nodes, edges=[])
    problems = _validate_graph(
        graph,
        text,
        figure_by_key(figures),
        _figure_ocr_texts(figures),
        _figure_source_texts(figures),
    )
    return graph, problems


def _figure_node(node_id: str, name: str) -> ArchitectureNode:
    return ArchitectureNode(
        id=node_id,
        name=name,
        source_type=EvidenceSourceType.FIGURE_OCR,
        figure_id="figure_1",
    )


def test_vision_only_label_is_attributed_to_vision():
    """A label no other reader saw is recorded as a vision read, because that is
    the only source that produced it and then confirmed it."""
    figure = _figure(vision_text="Sparse Gated Mixture of Experts")
    graph, _ = _validate([_figure_node("moe", "Sparse Gated Mixture of Experts")], [figure])

    node = graph.nodes[0]
    assert node.verification_status is VerificationStatus.COMPONENT_VERIFIED
    assert node.verified_via is VerificationSource.FIGURE_VISION
    assert vision_only_nodes(graph) == [node]


def test_ocr_wins_over_vision_when_both_read_the_label():
    """Priority is the whole point of recording a source: an independent reader
    sharing the label means the claim is not vision-only and must not be flagged
    for review."""
    figure = _figure(vision_text="Feed Forward\nSparse Expert Router")
    graph, problems = _validate([_figure_node("ff", "Feed Forward")], [figure])

    node = graph.nodes[0]
    assert node.verified_via is VerificationSource.FIGURE_OCR
    assert vision_only_nodes(graph) == []
    assert not any("Vision-only" in p for p in problems)


def test_text_layer_is_credited_before_ocr():
    """A vector figure's labels are already in the PDF, so a diagram label there
    was never an OCR or vision question."""
    figure = _figure(ocr_text="", text_text="Feed Forward", vision_text="Feed Forward")
    graph, _ = _validate([_figure_node("ff", "Feed Forward")], [figure])

    assert graph.nodes[0].verified_via is VerificationSource.FIGURE_TEXT_LAYER


def test_paper_text_claim_is_attributed_to_the_paper():
    figure = _figure()
    node = ArchitectureNode(
        id="enc",
        name="Encoder",
        quote="The encoder is composed of a stack of N = 6 identical layers.",
        source_type=EvidenceSourceType.FULL_TEXT,
    )
    graph, _ = _validate([node], [figure], text=ATTENTION_TEXT)

    assert graph.nodes[0].verification_status is VerificationStatus.TEXT_SUPPORTED
    assert graph.nodes[0].verified_via is VerificationSource.PAPER_TEXT
    assert vision_only_nodes(graph) == []


def test_unsupported_node_is_attributed_to_nothing():
    """An unverified claim must not be handed a reader. Attributing one would let
    a fabrication look reviewed."""
    figure = _figure()
    graph, _ = _validate([_figure_node("moe", "Sparse Gated Mixture of Experts")], [figure])

    assert graph.nodes[0].verification_status is VerificationStatus.UNKNOWN
    assert graph.nodes[0].verified_via is None


def test_vision_only_node_is_reported_for_review():
    figure = _figure(ocr_text="", vision_text="Sparse Gated Mixture of Experts")
    _, problems = _validate([_figure_node("moe", "Sparse Gated Mixture of Experts")], [figure])

    assert any(
        "Vision-only architecture node (Sparse Gated Mixture of Experts)" in p
        for p in problems
    )


def test_vision_only_names_get_a_dedicated_log_line(caplog):
    """The caller logs only the first couple of problems, which would bury every
    other message behind these, so the risk set also gets a line of its own."""
    figure = _figure(ocr_text="", vision_text="Sparse Expert Router\nSparse Gated MoE")
    with caplog.at_level("INFO"):
        _validate(
            [
                _figure_node("router", "Sparse Expert Router"),
                _figure_node("moe", "Sparse Gated MoE"),
            ],
            [figure],
        )

    line = "\n".join(r.getMessage() for r in caplog.records)
    assert "supported only by a vision read" in line
    assert "Sparse Expert Router" in line
    assert "Sparse Gated MoE" in line


def test_provenance_is_absent_when_no_sources_are_supplied():
    """Validation without the per-source breakdown still works; it simply cannot
    name a reader."""
    from research_agent.extraction.figure_context import figure_by_key
    from research_agent.extraction.paper_extractor import (
        _figure_ocr_texts,
        _validate_graph,
    )

    graph = ArchitectureGraph(nodes=[_figure_node("ff", "Feed Forward")], edges=[])
    problems = _validate_graph(
        graph, "", figure_by_key([_figure()]), _figure_ocr_texts([_figure()])
    )

    assert graph.nodes[0].verification_status is VerificationStatus.COMPONENT_VERIFIED
    assert graph.nodes[0].verified_via is None
    assert problems == []


def test_verified_via_survives_pruning():
    """The graph that gets stored is the pruned one, so a node that keeps its
    label has to keep its provenance too."""
    from research_agent.extraction.paper_extractor import _validate_and_prune

    figure = _figure(ocr_text="", vision_text="Sparse Gated Mixture of Experts")
    insight = _insight(
        {
            "architecture_graph": {
                "type": "moe",
                "nodes": [
                    {
                        "id": "moe",
                        "name": "Sparse Gated Mixture of Experts",
                        "source_type": "figure_ocr",
                        "figure_id": "figure_1",
                    }
                ],
                "edges": [],
            }
        }
    )
    validate_insights(insight, ATTENTION_TEXT, [figure])
    _validate_and_prune(insight, ATTENTION_TEXT, [figure])

    graph = insight.architecture_graph
    assert graph is not None
    assert graph.nodes[0].verified_via is VerificationSource.FIGURE_VISION
