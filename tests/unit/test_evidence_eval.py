"""Unit tests for the deterministic evidence validation harness (Phase 3)."""

import json

import pytest

from research_agent.eval.evidence_eval import (
    _ALL_VERDICTS,
    FIGURE_MATCHED,
    FIGURE_MISMATCH,
    MATCHED,
    MISMATCHED,
    NO_FIGURE,
    NO_FULL_TEXT,
    NO_QUOTE,
    PAGE_MISMATCH,
    SECTION_MISMATCH,
    evaluate_figure_span,
    evaluate_paper,
    evaluate_span,
    harvest,
    main,
    report_markdown,
)
from research_agent.extraction.paper_extractor import _normalize_text
from research_agent.models.schemas import (
    ArchitectureComponent,
    ArchitectureEdge,
    ArchitectureGraph,
    ArchitectureNode,
    ArchitectureRelationship,
    ArchitectureTypology,
    Evidence,
    EvidenceSourceType,
    PaperAnalysisStatus,
    PaperInsight,
    VerificationStatus,
)
from research_agent.storage import db as store

TEXT = (
    "We replace recurrent layers with multi-head self-attention and position-wise "
    "feed-forward networks. The encoder stacks N layers; the decoder stacks N too. "
    "Layer normalization is applied before each sub-layer."
)
SECTIONS = [
    {"title": "Introduction", "content": "We replace recurrent layers with multi-head self-attention."},
    {"title": "Method", "content": "The encoder stacks N layers; the decoder stacks N too."},
]
PAGES = [
    "We replace recurrent layers with multi-head self-attention.",
    "The encoder stacks N layers; the decoder stacks N too.",
]


@pytest.fixture(autouse=True)
def _tmp_db(tmp_path, monkeypatch):
    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    store.init_db()


def _insight(paper_id="p1") -> PaperInsight:
    return PaperInsight(
        paper_id=paper_id,
        title="T",
        problem="p",
        research_question="q",
        key_idea="i",
        method="m",
        architecture="a",
        status=PaperAnalysisStatus.ANALYSIS_COMPLETE,
        evidence=[
            Evidence(claim="Uses attention.", quote="multi-head self-attention", section="Introduction", page=1),
            Evidence(claim="Uses attention suites.", quote="completely fabricated", section="Introduction", page=1),
            Evidence(claim="No span.", quote=None),
            Evidence(claim="Wrong section.", quote="decoder stacks N too", section="Introduction", page=None),
            Evidence(claim="Wrong page.", quote="multi-head self-attention", section=None, page=2),
        ],
        architecture_components=[
            ArchitectureComponent(
                name="Encoder",
                typology=ArchitectureTypology.ENCODER,
                role="stacks N layers",
                description="Encoder.",
                quote="The encoder stacks N layers",
                section="Method",
                page=None,
            ),
            ArchitectureComponent(
                name="Decoder",
                typology=ArchitectureTypology.DECODER,
                role="stacks N layers",
                description="Decoder.",
                quote="Nonexistent decoder text",
                section="Method",
            ),
        ],
    )


def test_evaluate_span_verdicts():
    full = TEXT.replace("\n", " ")
    norm = _normalize_text(full)
    assert evaluate_span("multi-head self-attention", full_text_norm=norm)[0] == MATCHED
    assert evaluate_span("gibberish", full_text_norm=norm)[0] == MISMATCHED
    assert evaluate_span("", full_text_norm=norm)[0] == NO_QUOTE
    assert evaluate_span(None, full_text_norm=norm)[0] == NO_QUOTE
    assert evaluate_span("x", full_text_norm="")[0] == NO_FULL_TEXT


def test_evaluate_span_section_and_page_checks():
    full = TEXT.replace("\n", " ")
    norm = _normalize_text(full)
    sections = SECTIONS
    pages = PAGES
    verdict, note = evaluate_span(
        "decoder stacks N too", full_text_norm=norm, sections=sections, section_title="Introduction"
    )
    assert verdict == SECTION_MISMATCH
    assert "not inside the cited section" in note
    verdict, note = evaluate_span(
        "decoder stacks N too", full_text_norm=norm, sections=sections, section_title="Method"
    )
    assert verdict == MATCHED
    verdict, note = evaluate_span(
        "multi-head self-attention", full_text_norm=norm, page_texts=pages, page=2
    )
    assert verdict == PAGE_MISMATCH
    verdict, note = evaluate_span(
        "multi-head self-attention", full_text_norm=norm, page_texts=pages, page=1
    )
    assert verdict == MATCHED


def test_evaluate_paper_marks_rows():
    paper = evaluate_paper(_insight(), {"text": TEXT, "page_texts": PAGES, "sections": SECTIONS})
    verdicts = {r["verdict"] for r in paper["items"]}
    assert MATCHED in verdicts
    assert MISMATCHED in verdicts
    assert SECTION_MISMATCH in verdicts
    assert PAGE_MISMATCH in verdicts
    assert NO_QUOTE in verdicts
    kinds = {r["kind"] for r in paper["items"]}
    assert kinds == {"evidence", "component"}
    assert paper["graded"] >= 1
    assert paper["supported_pct"] is not None


def test_harvest_without_document_marks_no_full_text(tmp_path):
    with store.session_scope() as session:
        store.save_analysis(session, _insight())
    report = harvest(paper_ids=["p1"])
    assert len(report["papers"]) == 1
    counts = report["papers"][0]["counts"]
    assert counts[NO_FULL_TEXT] == 6  # every quote-bearing item (4 evidence + 2 components)
    assert counts[NO_QUOTE] == 1
    assert counts[MATCHED] == counts[MISMATCHED] == 0


def test_harvest_with_stored_document(tmp_path):
    record = {"text": TEXT, "page_texts": PAGES, "sections": SECTIONS, "extractor_version": "1"}
    with store.session_scope() as session:
        assert store.import_parsed_json(session, "p1", "T", record, "1")
        store.save_analysis(session, _insight())
    report = harvest(paper_ids=["p1"])
    paper = report["papers"][0]
    assert paper["paper_id"] == "p1"
    assert paper["counts"][MATCHED] >= 2
    assert paper["counts"][MISMATCHED] >= 2
    assert report["supported_pct"] is not None
    assert report["counts"][MATCHED] == paper["counts"][MATCHED]


def test_report_markdown_renders_marks():
    # Built from the module's verdict list so a new verdict cannot silently go
    # unreported in the markdown.
    report = {
        "generated_at": "now",
        "papers": [evaluate_paper(_insight(), {"text": TEXT})],
        "counts": {v: 1 for v in _ALL_VERDICTS},
        "graded": 4,
        "supported": 1,
        "supported_pct": 25.0,
    }
    md = report_markdown(report)
    assert "## Aggregate" in md
    assert "matched" in md
    assert "p1" in md
    for verdict in _ALL_VERDICTS:
        assert f"- {verdict}:" in md


def test_main_cli_writes_report(tmp_path):
    with store.session_scope() as session:
        store.save_analysis(session, _insight())
    out = tmp_path / "out"
    exit_code = main(["--paper", "p1", "--out", str(out)])
    assert exit_code == 0
    files = list(out.glob("evidence_report_*.json"))
    assert files
    payload = json.loads(files[0].read_text())
    assert payload["papers"][0]["paper_id"] == "p1"


def test_fixture_paper_evidence_evaluates(tmp_path):
    """End-to-end over the real stored Attention-Is-All-You-Need parse."""
    fixture = (
        __import__("pathlib").Path(__file__).resolve().parents[2] / "data" / "parsed" / "1706.03762.json"
    )
    if not fixture.exists():
        pytest.skip("stored 1706.03762 parse not available")
    record = json.loads(fixture.read_text())
    insight = PaperInsight(
        paper_id="1706.03762",
        title="Attention Is All You Need",
        problem="p",
        research_question="q",
        key_idea="i",
        method="m",
        architecture="a",
        status=PaperAnalysisStatus.ANALYSIS_COMPLETE,
        evidence=[
            Evidence(
                claim="self-attention replaces RNNs",
                quote="replacing RNNs with self-attention",
                section=None,
                page=None,
            )
        ],
        architecture_components=[
            ArchitectureComponent(
                name="Self-attention",
                typology=ArchitectureTypology.ATTENTION,
                role="replaces recurrent layers",
                description="Attention.",
                quote="replacing RNNs with self-attention",
                section=None,
                page=None,
            )
        ],
    )
    with store.session_scope() as session:
        assert store.import_parsed_json(session, "1706.03762", "Attention Is All You Need", record, record.get("extractor_version") or "1")
        store.save_analysis(session, insight)
    report = harvest(paper_ids=["1706.03762"])
    paper = report["papers"][0]
    rows_by_kind = {r["kind"]: r for r in paper["items"]}
    assert rows_by_kind["evidence"]["verdict"] == MATCHED
    assert rows_by_kind["component"]["verdict"] == MATCHED
    assert paper["counts"][MATCHED] == 2

# --------------------------------------------------------------------------
# Figure-sourced evidence and graph claims
# --------------------------------------------------------------------------

# The raster labels from the Attention paper's Figure 1. None of these strings
# appear in the paper's text layer, so a text-only check would report every one
# of them as fabricated.
FIGURE_OCR = "Output\nProbabilities\nAdd & Norm\nFeed Forward\nMulti-Head Attention\nEmbedding"
FIGURES = [{"figure_key": "figure_1", "page": 3, "ocr_text": FIGURE_OCR, "ocr_status": "ok"}]


def test_figure_label_absent_from_text_is_matched_not_mismatched():
    """A diagram label is real evidence. Scoring it "mismatched" because it is
    not in the text layer would report a true claim as fabricated."""
    verdict, note = evaluate_figure_span("Feed Forward", "figure_1", {"figure_1": FIGURE_OCR})
    assert verdict == FIGURE_MATCHED
    assert "figure_1" in note


def test_figure_claim_not_in_the_ocr_is_a_real_mismatch():
    verdict, _ = evaluate_figure_span("Sparse Gated MoE", "figure_1", {"figure_1": FIGURE_OCR})
    assert verdict == FIGURE_MISMATCH


def test_figure_claim_naming_an_unstored_figure_is_unverifiable_not_fabricated():
    verdict, _ = evaluate_figure_span("Feed Forward", "figure_9", {"figure_1": FIGURE_OCR})
    assert verdict == NO_FIGURE


def test_figure_claim_with_no_figure_id_is_unverifiable():
    verdict, _ = evaluate_figure_span("Feed Forward", None, {"figure_1": FIGURE_OCR})
    assert verdict == NO_FIGURE


def _graph_insight() -> PaperInsight:
    insight = _insight()
    insight.architecture_graph = ArchitectureGraph(
        type="transformer",
        partial=True,
        nodes=[
            ArchitectureNode(
                id="ffn",
                name="Feed Forward",
                typology=ArchitectureTypology.FEEDFORWARD,
                source_type=EvidenceSourceType.FIGURE_OCR,
                verification_status=VerificationStatus.COMPONENT_VERIFIED,
                quote="Feed Forward",
                figure_id="figure_1",
            ),
            ArchitectureNode(
                id="norm",
                name="Layer normalization",
                typology=ArchitectureTypology.NORMALIZATION,
                source_type=EvidenceSourceType.FULL_TEXT,
                verification_status=VerificationStatus.TEXT_SUPPORTED,
                quote="Layer normalization is applied before each sub-layer",
            ),
        ],
        edges=[
            ArchitectureEdge(
                id="ffn__data_flow__norm",
                source="ffn",
                target="norm",
                relationship=ArchitectureRelationship.DATA_FLOW,
                quote="Layer normalization is applied before each sub-layer",
            ),
            # Both endpoints are OCR-verified, but nothing in the paper text
            # states this connection, so it must not grade as matched.
            ArchitectureEdge(
                id="norm__contains__ffn",
                source="norm",
                target="ffn",
                relationship=ArchitectureRelationship.CONTAINS,
                source_type=EvidenceSourceType.FIGURE_OCR,
                quote="Feed Forward",
            ),
        ],
    )
    return insight


def test_graph_nodes_and_edges_are_graded_separately():
    paper = evaluate_paper(_graph_insight(), {"text": TEXT, "figures": FIGURES})
    kinds = [row["kind"] for row in paper["items"]]
    assert kinds.count("graph_node") == 2
    assert kinds.count("graph_edge") == 2

    nodes = {r["claim"]: r for r in paper["items"] if r["kind"] == "graph_node"}
    # The OCR-only node verifies against the figure store...
    assert nodes["Feed Forward"]["verdict"] == FIGURE_MATCHED
    # ...and the text-backed one against the text.
    assert nodes["Layer normalization"]["verdict"] == MATCHED

    edges = {r["claim"]: r for r in paper["items"] if r["kind"] == "graph_edge"}
    # ffn -> norm is stated in the prose, so it grades as matched...
    assert edges["ffn -> norm"]["verdict"] == MATCHED
    # ...while norm -> ffn cites a figure label. The quote matches the figure,
    # but the connection is in neither source, so it is a mismatch: a diagram
    # shows blocks sitting next to each other, not data flowing between them.
    assert edges["norm -> ffn"]["verdict"] == MISMATCHED


def test_graph_edge_to_missing_node_is_reported_as_mismatch():
    insight = _graph_insight()
    insight.architecture_graph.edges[0].source = "does_not_exist"
    paper = evaluate_paper(insight, {"text": TEXT, "figures": FIGURES})
    edge = next(r for r in paper["items"] if r["kind"] == "graph_edge" and "does_not_exist" in r["claim"])
    assert edge["verdict"] == MISMATCHED
    assert "not in the graph" in edge["note"]


def test_paper_summary_reports_graph_shape():
    paper = evaluate_paper(_graph_insight(), {"text": TEXT, "figures": FIGURES})
    assert paper["graph"]["present"] is True
    assert paper["graph"]["nodes"] == 2
    assert paper["graph"]["edges"] == 2
    assert paper["graph"]["partial"] is True
    assert paper["graph"]["ocr_verified_nodes"] == 1
    assert paper["graph"]["text_verified_nodes"] == 1
    assert paper["graph"]["text_supported_edges"] == 1
    assert paper["graph"]["unverified_edges"] == 1


def test_graph_summary_is_derived_from_verdicts_not_stored_status():
    """A stored status field can be stale or hand-written. The harness exists to
    re-derive the verdict from source, so the summary must follow the verdicts."""
    insight = _graph_insight()
    # Claim everything is verified without supplying any supporting text.
    for node in insight.architecture_graph.nodes:
        node.verification_status = VerificationStatus.TEXT_SUPPORTED
    for edge in insight.architecture_graph.edges:
        edge.verification_status = VerificationStatus.TEXT_SUPPORTED
    paper = evaluate_paper(insight, {"text": TEXT, "figures": FIGURES})
    assert paper["graph"]["text_supported_edges"] == 1
    assert paper["graph"]["unverified_edges"] == 1


def test_graph_edge_relationship_and_direction_are_preserved():
    """The report must not flatten direction or relationship, since a
    "contains" edge drawn the wrong way round is a different architecture."""
    paper = evaluate_paper(_graph_insight(), {"text": TEXT, "figures": FIGURES})
    edge = next(r for r in paper["items"] if r["claim"] == "ffn -> norm")
    assert edge["relationship"] == "data_flow"
    assert edge["source_type"] == "full_text"


def test_figure_matched_counts_towards_supported():
    paper = evaluate_paper(_graph_insight(), {"text": TEXT, "figures": FIGURES})
    assert paper["counts"][FIGURE_MATCHED] == 1
    assert paper["supported"] == paper["counts"][MATCHED] + paper["counts"][FIGURE_MATCHED]


def test_paper_without_figures_reports_figure_claims_as_unverifiable():
    """A paper analysed before figure storage existed still loads, and its
    figure-sourced claims are reported as unverifiable rather than fabricated."""
    paper = evaluate_paper(_graph_insight(), {"text": TEXT})
    assert paper["counts"][NO_FIGURE] == 1
    assert paper["counts"][FIGURE_MATCHED] == 0
