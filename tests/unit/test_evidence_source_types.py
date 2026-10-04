"""Unit tests for evidence source types on prose claims (Phase 2).

The gap this closes: `Evidence` had no `source_type`, so every prose claim was
checked against the PDF text layer only. A claim resting on a label drawn
inside a diagram — genuinely absent from the text layer — was hard-rejected at
`paper_extractor.py`'s evidence loop even though the figure store could prove
it. §13 says figure/OCR evidence is valid grounding, so the claim now names its
figure and is judged there instead.

The safety property that must hold alongside it: declaring a figure source
must not become a way to dodge a text check that would otherwise have failed.
"""

import pytest

from research_agent.extraction.paper_extractor import (
    _drop_unverified_evidence,
    _parse_evidence,
    _prune_unverified_graph,
    validate_insights,
)
from research_agent.models.schemas import (
    ArchitectureGraph,
    ArchitectureNode,
    Evidence,
    EvidenceSourceType,
    PaperInsight,
    PaperMetadata,
    VerificationStatus,
)

PAPER_TEXT = (
    "The encoder is composed of a stack of N = 6 identical layers. "
    "Layer normalization is applied to the output of each sub-layer."
)

ARCHITECTURE_FIGURE = {
    "figure_key": "figure_1",
    "figure_number": 1,
    "page": 3,
    "caption": "Figure 1: The Transformer - model architecture.",
    "source_kind": "raster",
    "ocr_text": "Output\nAdd & Norm\nFeed Forward\nScaled Dot-Product Attention",
    "ocr_status": "ok",
}

CAPTION_FIGURE = {
    "figure_key": "figure_2",
    "figure_number": 2,
    "page": 4,
    "caption": "Table 1: BLEU scores on the WMT 2014 English-German test set.",
    "source_kind": "raster",
    "ocr_text": "",
    "ocr_status": "skipped",
}


def _paper() -> PaperMetadata:
    return PaperMetadata(
        paper_id="p1",
        title="Attention Is All You Need",
        authors=["A"],
        abstract="abs",
        published_date="2017-06-12",
    )


def _insight(evidence: list[Evidence]) -> PaperInsight:
    return PaperInsight(
        paper_id="p1",
        title="T",
        problem="p",
        research_question="q",
        key_idea="k",
        method="m",
        architecture="a",
        evidence=evidence,
        field_evidence={"method": list(evidence)},
    )


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------


def test_evidence_defaults_to_the_text_layer():
    """Full text is the only default: it still has to pass verbatim matching, so
    an item that says nothing about its source is verified, not trusted."""
    e = Evidence(claim="c")
    assert e.source_type is EvidenceSourceType.FULL_TEXT
    assert e.figure_id is None


def test_source_type_enums_are_extended_but_keep_their_meaning():
    """The taxonomy §13 asks for is declared; only figure/caption are actually
    populated, because those are the only surfaces captured today."""
    values = {t.value for t in EvidenceSourceType}
    assert {"full_text", "figure_ocr", "caption", "inferred"} <= values
    assert {"table", "citation", "metadata"} <= values


def test_parse_evidence_reads_source_type_and_figure_id():
    flat, _ = _parse_evidence(
        [
            {
                "claim": "drawn block",
                "source_type": "figure_ocr",
                "figure_id": "figure_1",
                "quote": "Feed Forward",
            }
        ],
        "p1",
    )
    assert flat[0].source_type is EvidenceSourceType.FIGURE_OCR
    assert flat[0].figure_id == "figure_1"


def test_parse_evidence_will_not_let_the_model_pick_an_unchecked_type():
    """An unknown type falls back to full_text, so it is still quote-checked
    rather than silently treated as a figure/caption claim."""
    flat, _ = _parse_evidence(
        [{"claim": "c", "source_type": "definitely_not_real", "figure_id": "figure_1"}],
        "p1",
    )
    assert flat[0].source_type is EvidenceSourceType.FULL_TEXT
    assert flat[0].figure_id == "figure_1"


# --------------------------------------------------------------------------
# The headline fix: a figure-backed prose claim is no longer hard-rejected
# --------------------------------------------------------------------------


def test_drawn_label_claim_is_accepted_from_the_figure_store():
    """"Add & Norm" is drawn in Figure 1 and appears nowhere in the text layer.
    Reporting it as fabricated was the exact failure §13 rules out."""
    evidence = Evidence(
        claim="Add & Norm",
        source_type=EvidenceSourceType.FIGURE_OCR,
        figure_id="figure_1",
        quote="Add & Norm",
    )
    errors = validate_insights(
        _insight([evidence]), PAPER_TEXT, [ARCHITECTURE_FIGURE]
    )
    assert errors == []


def test_caption_sourced_claim_is_accepted_from_the_caption():
    """Table 1's caption is a stored, retrievable surface — same rule."""
    evidence = Evidence(
        claim="BLEU scores on WMT 2014 English-German",
        source_type=EvidenceSourceType.CAPTION,
        figure_id="figure_2",
        quote="BLEU scores on the WMT 2014 English-German test set",
    )
    errors = validate_insights(_insight([evidence]), PAPER_TEXT, [CAPTION_FIGURE])
    assert errors == []


def test_figure_claim_without_a_figure_id_is_rejected():
    """Without a figure_id there is nothing to check against, so the item cannot
    claim figure provenance at all."""
    evidence = Evidence(
        claim="Add & Norm",
        source_type=EvidenceSourceType.FIGURE_OCR,
        figure_id=None,
        quote="Add & Norm",
    )
    errors = validate_insights(
        _insight([evidence]), PAPER_TEXT, [ARCHITECTURE_FIGURE]
    )
    assert any("figure_id" in e for e in errors)


def test_figure_claim_against_an_unknown_figure_is_rejected():
    evidence = Evidence(
        claim="Add & Norm",
        source_type=EvidenceSourceType.FIGURE_OCR,
        figure_id="figure_99",
        quote="Add & Norm",
    )
    errors = validate_insights(
        _insight([evidence]), PAPER_TEXT, [ARCHITECTURE_FIGURE]
    )
    assert any("unknown figure" in e for e in errors)


def test_figure_claim_absent_from_that_figure_is_rejected():
    """Naming a real figure is not enough: the label has to be in it."""
    evidence = Evidence(
        claim="Quantum Kernel Router",
        source_type=EvidenceSourceType.FIGURE_OCR,
        figure_id="figure_1",
        quote="Quantum Kernel Router",
    )
    errors = validate_insights(
        _insight([evidence]), PAPER_TEXT, [ARCHITECTURE_FIGURE]
    )
    assert errors


def test_declaring_figure_ocr_does_not_excuse_a_figure_free_text():
    """A text claim with an invented quote must still fail, whether or not the
    model tries to dress it as a figure claim."""
    evidence = Evidence(claim="c", quote="a span that is in no source at all")
    errors = validate_insights(
        _insight([evidence]), PAPER_TEXT, [ARCHITECTURE_FIGURE]
    )
    assert any("Unverified evidence quote" in e for e in errors)


def test_text_claim_in_the_paper_still_passes():
    evidence = Evidence(claim="c", quote="stack of N = 6 identical layers")
    assert validate_insights(_insight([evidence]), PAPER_TEXT, [ARCHITECTURE_FIGURE]) == []


# --------------------------------------------------------------------------
# Validator and pruner must agree
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "evidence",
    [
        Evidence(claim="c", quote="a span that is in no source at all"),
        Evidence(
            claim="Add & Norm",
            source_type=EvidenceSourceType.FIGURE_OCR,
            figure_id="figure_1",
            quote="Add & Norm",
        ),
        Evidence(
            claim="Quantum Kernel Router",
            source_type=EvidenceSourceType.FIGURE_OCR,
            figure_id="figure_1",
            quote="Quantum Kernel Router",
        ),
        Evidence(claim="c", quote="stack of N = 6 identical layers"),
    ],
    ids=["bad_text", "good_figure", "bad_figure", "good_text"],
)
def test_validate_and_prune_never_disagree(evidence):
    """An item must not be reported as an error and then survive the prune, nor
    be pruned with nothing recorded. The two share one rule for this reason."""
    errors = validate_insights(
        _insight([evidence]), PAPER_TEXT, [ARCHITECTURE_FIGURE]
    )
    pruned = _drop_unverified_evidence(
        _insight([evidence]), PAPER_TEXT, [ARCHITECTURE_FIGURE]
    )
    assert bool(errors) == (len(pruned.evidence) == 0), (
        f"validator said {errors!r} but prune kept {len(pruned.evidence)} item(s)"
    )


def test_grouped_field_evidence_is_pruned_consistently():
    """field_evidence holds the same objects, so a drop has to reach both lists
    or the UI shows a claim under a field with no evidence behind it."""
    evidence = Evidence(claim="c", quote="a span that is in no source at all")
    pruned = _drop_unverified_evidence(
        _insight([evidence]), PAPER_TEXT, [ARCHITECTURE_FIGURE]
    )
    assert pruned.evidence == []
    assert pruned.field_evidence == {}


# --------------------------------------------------------------------------
# Caption parity: validate graded caption nodes, prune dropped them
# --------------------------------------------------------------------------


def _graph_with(source_type: str, *, name: str, quote: str | None) -> ArchitectureGraph:
    return ArchitectureGraph(
        type="Transformer",
        nodes=[
            ArchitectureNode(
                id="enc",
                name=name,
                typology="encoder",
                quote=quote,
                source_type=EvidenceSourceType(source_type),
                figure_id="figure_1",
            )
        ],
        edges=[],
    )


def _figure_index() -> dict[str, dict]:
    return {f["figure_key"]: f for f in [ARCHITECTURE_FIGURE]}


def test_caption_sourced_node_is_not_pruned_by_the_text_rule():
    """The quote lives in the figure's caption and nowhere in the text layer.
    _validate_graph already graded caption nodes against the figure store; the
    pruner only special-cased FIGURE_OCR, so it dropped what was accepted."""
    graph = _graph_with("caption", name="The Transformer", quote="the model architecture")
    kept = _prune_unverified_graph(
        graph,
        PAPER_TEXT,
        _figure_index(),
        {"figure_1": ARCHITECTURE_FIGURE["caption"]},
    )
    assert kept is not None
    assert [n.id for n in kept.nodes] == ["enc"]


def test_node_accepted_on_its_name_is_kept_by_the_pruner():
    """A drawn label with no quote is the case _check_figure_claim handles via
    name=. The pruner never passed name=, so it dropped nodes the validator had
    just marked figure-verified."""
    graph = _graph_with("figure_ocr", name="Add & Norm", quote=None)
    kept = _prune_unverified_graph(
        graph,
        PAPER_TEXT,
        _figure_index(),
        {"figure_1": ARCHITECTURE_FIGURE["ocr_text"]},
    )
    assert kept is not None
    assert [n.id for n in kept.nodes] == ["enc"]


def test_figure_ocr_node_still_pruned_when_the_label_is_absent():
    graph = _graph_with("figure_ocr", name="Quantum Kernel Router", quote=None)
    kept = _prune_unverified_graph(
        graph,
        PAPER_TEXT,
        _figure_index(),
        {"figure_1": ARCHITECTURE_FIGURE["ocr_text"]},
    )
    assert kept is None


# --------------------------------------------------------------------------
# The prompt/schema must actually ask for it
# --------------------------------------------------------------------------


def test_extraction_schema_exposes_source_type_and_figure_id():
    from research_agent.extraction.paper_extractor import _EXTRACTION_SCHEMA

    props = _EXTRACTION_SCHEMA["properties"]["evidence"]["items"]["properties"]
    assert props["source_type"]["enum"] == ["full_text", "figure_ocr", "caption"]
    assert props["figure_id"]["type"] == ["string", "null"]


def test_extraction_prompt_explains_the_figure_escape_hatch_and_its_cost():
    from research_agent.extraction.paper_extractor import _EXTRACTION_PROMPT

    lowered = _EXTRACTION_PROMPT.lower()
    assert "figure_ocr" in lowered
    assert "figure_id" in lowered
    # the model has to know the claim is checked, or it will over-declare
    assert "discarded" in lowered


# --------------------------------------------------------------------------
# Provenance must survive a save/load cycle
# --------------------------------------------------------------------------


def test_evidence_provenance_survives_persistence(tmp_path, monkeypatch):
    """Saved via model_dump and reloaded with Evidence(**entry), so the new
    fields should carry through untouched. Asserted rather than assumed: a
    silently dropped figure_id would send every figure claim back to the text
    rule on the next read."""
    from research_agent.config.settings import settings
    from research_agent.storage import db as store

    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path / 'e.db'}")
    store.init_db()

    with store.session_scope() as session:
        store.save_analysis(
            session,
            PaperInsight(
                paper_id="p1",
                title="T",
                problem="p",
                research_question="q",
                key_idea="k",
                method="m",
                architecture="a",
                evidence=[
                    Evidence(
                        claim="Add & Norm",
                        source_type=EvidenceSourceType.FIGURE_OCR,
                        figure_id="figure_1",
                        quote="Add & Norm",
                    ),
                    Evidence(claim="text claim", quote="stack of N = 6 identical layers"),
                ],
            ),
        )
    with store.session_scope() as session:
        loaded = store.load_analysis(session, "p1")

    by_claim = {e.claim: e for e in loaded.evidence}
    assert by_claim["Add & Norm"].source_type is EvidenceSourceType.FIGURE_OCR
    assert by_claim["Add & Norm"].figure_id == "figure_1"
    # the default is applied on read, so a legacy row with no stored type is
    # still quote-checked as text rather than treated as untyped
    assert by_claim["text claim"].source_type is EvidenceSourceType.FULL_TEXT
    assert by_claim["text claim"].figure_id is None


# --------------------------------------------------------------------------
# Eval harness must grade the same surface the pipeline accepts
# --------------------------------------------------------------------------


def test_eval_figure_index_includes_caption_and_vector_text():
    """A caption-sourced claim that production accepts was graded `no_figure`
    by the harness, so the two disagreed about the same paper."""
    from research_agent.eval.evidence_eval import _figure_ocr_index

    figures = [
        {
            "figure_key": "f1",
            "ocr_text": "",
            "text_text": "",
            "caption": "Table 1: BLEU scores on WMT 2014.",
        },
        {"figure_key": "f2", "ocr_text": "Add & Norm", "text_text": "", "caption": ""},
        {"figure_key": "f3", "ocr_text": "", "text_text": "", "caption": ""},
    ]
    index = _figure_ocr_index(figures)
    # caption-only figure is present, unlike before
    assert "f1" in index and "BLEU" in index["f1"]
    assert "f2" in index
    # a figure with no searchable text at all stays absent
    assert "f3" not in index


# --------------------------------------------------------------------------
# Figure attribution: a drawn label is evidence the text layer cannot supply
# --------------------------------------------------------------------------


def _unnamed_figure_graph(node_name: str, *, quote: str | None = None) -> ArchitectureGraph:
    """A node the model declared no provenance for: source_type full_text and no
    figure_id, which is what a real extraction returns for drawn components."""
    return ArchitectureGraph(
        type="Transformer",
        nodes=[
            ArchitectureNode(
                id="enc",
                name=node_name,
                typology="encoder",
                quote=quote,
                source_type=EvidenceSourceType.FULL_TEXT,
                figure_id=None,
            )
        ],
        edges=[],
    )


def _graded_node(graph: ArchitectureGraph) -> ArchitectureNode:
    """Run the evidence loop the way production does, via validate_insights."""
    insight = _insight([])
    insight.architecture_graph = graph
    validate_insights(insight, PAPER_TEXT, [ARCHITECTURE_FIGURE])
    return graph.nodes[0]


def test_node_drawn_only_in_a_figure_is_attributed_to_that_figure():
    """"Feed Forward" is drawn in the figure and absent from PAPER_TEXT. Before,
    the text-only check rejected it and BERT was left with two of its nodes."""
    node = _graded_node(_unnamed_figure_graph("Feed Forward"))
    assert node.source_type == EvidenceSourceType.FIGURE_OCR
    assert node.figure_id == "figure_1"
    assert node.verification_status == VerificationStatus.COMPONENT_VERIFIED


def test_attributed_node_survives_the_pruner():
    """Attribution only helps if the pruner keeps it. The text-sourced fallback
    branch runs _check_figure_claim without name=, so this is the behaviour that
    actually decides whether the node reaches the UI."""
    graph = _unnamed_figure_graph("Add & Norm")
    _graded_node(graph)
    kept = _prune_unverified_graph(
        graph, PAPER_TEXT, _figure_index(), {"figure_1": ARCHITECTURE_FIGURE["ocr_text"]}
    )
    assert kept is not None
    assert [n.id for n in kept.nodes] == ["enc"]


def test_attribution_tolerates_the_gap_between_prose_name_and_drawn_label():
    """Prose writes "Scaled Dot-Product Attention"; the drawing labels the same
    box "Scaled Dot-Product Attention" with different spacing and hyphens, so
    exact substring matching is too brittle to be the only rule."""
    node = _graded_node(_unnamed_figure_graph("Scaled Dot Product Attention"))
    assert node.verification_status == VerificationStatus.COMPONENT_VERIFIED


def test_generic_label_is_not_attributed_to_an_incidental_figure():
    """Axis labels and box headers make "Input"/"Output"/"loss" appear in almost
    any figure. Crediting those would promote a guess to component-verified, so
    a single short generic word must never match."""
    # "Output" is a literal box header in the fixture, so this is the real test:
    # the word is genuinely present and must still be refused.
    for label in ("Output", "Input", "loss", "data"):
        node = _graded_node(_unnamed_figure_graph(label))
        assert node.figure_id is None, label
        assert node.verification_status != VerificationStatus.COMPONENT_VERIFIED, label


def test_absent_label_is_not_attributed_to_any_figure():
    node = _graded_node(_unnamed_figure_graph("Quantum Teleportation Unit"))
    assert node.figure_id is None
    assert node.verification_status == VerificationStatus.INFERRED


def test_declared_figure_provenance_is_never_overwritten():
    """When the model names a figure we found no matching label in, the claim must
    stay pinned to that figure rather than being reassigned to whichever figure
    happened to match. Note the node keeps full_text provenance here, so the
    figure check does not run and it is graded inferred, not component_verified."""
    graph = _unnamed_figure_graph("Quantum Teleportation Unit")
    graph.nodes[0].figure_id = "figure_1"
    node = _graded_node(graph)
    assert node.figure_id == "figure_1"
    assert node.verification_status != VerificationStatus.COMPONENT_VERIFIED


def test_figure_provenance_declared_by_the_model_is_graded_not_reassigned():
    """A node that names its own figure is judged against that figure, so a label
    the stored text contradicts cannot be rescued by another figure's label."""
    graph = _unnamed_figure_graph("Quantum Teleportation Unit")
    graph.nodes[0].source_type = EvidenceSourceType.FIGURE_OCR
    graph.nodes[0].figure_id = "figure_1"
    node = _graded_node(graph)
    assert node.figure_id == "figure_1"
    assert node.verification_status == VerificationStatus.UNKNOWN


def test_verbatim_text_evidence_is_untouched_by_attribution():
    """A node already backed by prose must stay text-supported, not be re-sourced
    to a figure just because its name also appears in one."""
    graph = _unnamed_figure_graph("Feed Forward", quote="output of each sub-layer")
    node = _graded_node(graph)
    assert node.source_type == EvidenceSourceType.FULL_TEXT
    assert node.figure_id is None
    assert node.verification_status == VerificationStatus.TEXT_SUPPORTED
