"""Figure reading for figures whose labels exist only as pixels.

Two properties are load-bearing here, beyond the parsing itself.

First, the stage is inert without configuration. It costs nothing when off, so
a missing key or a missing model degrades to "skipped" rather than raising --
a paper must never fail because an optional stage had nothing to work with.

Second, and more importantly, read labels are verified exactly like OCR. They
are added to the same searchable bag, so a component drawn in a raster
architecture can reach component_verified, while an edge -- which reads only the
paper text -- cannot be verified by anything read off a picture. That asymmetry
is the reason a vision read can enrich a graph without ever inventing a
connection in it.
"""

from __future__ import annotations

import json

import pytest

from research_agent.config.settings import Settings, settings
from research_agent.extraction import figure_reader
from research_agent.extraction.figure_reader import (
    enrich_figures_with_vision,
    join_labels,
    needs_vision_read,
    parse_figure_read,
    render_figure_crop,
    vision_configured,
)
from research_agent.extraction.paper_extractor import (
    _check_figure_claim,
    _figure_ocr_texts,
    _prune_unverified_graph,
    validate_insights,
)
from research_agent.models.schemas import (
    ArchitectureEdge,
    ArchitectureGraph,
    ArchitectureNode,
    ArchitectureRelationship,
    EvidenceSourceType,
    PaperInsight,
    VerificationStatus,
)


def _vision_settings(**overrides):
    base = {
        "FIGURE_VISION_ENABLED": True,
        "FIGURE_VISION_MODEL": "some-vlm",
        "FIGURE_VISION_API_KEY": "key",
        "FIGURE_VISION_BASE_URL": "https://example.invalid/v1",
        "FIGURE_VISION_MIN_TEXT_CHARS": 400,
        "FIGURE_VISION_DPI": 200,
        "FIGURE_VISION_MAX_FIGURES": 4,
    }
    base.update(overrides)
    for name, value in base.items():
        setattr(settings, name, value)
    return base


def _restore(originals: dict[str, object]) -> None:
    for name, value in originals.items():
        setattr(settings, name, value)


# --------------------------------------------------------------------------
# Configuration: opt-in, and inert without a model or key
# --------------------------------------------------------------------------


def test_vision_read_is_off_by_default():
    """Shipping it enabled would mean every run attempts a paid call against a
    provider that may not exist, so the default has to be off.

    Asserted against the declared field default rather than the resolved
    settings object: `settings` picks up a developer's .env, so this would
    otherwise fail purely because someone switched the stage on locally.
    """
    assert Settings.model_fields["FIGURE_VISION_ENABLED"].default is False


def test_disabled_stage_reports_itself_unconfigured():
    originals = {n: getattr(settings, n) for n in (
        "FIGURE_VISION_ENABLED", "FIGURE_VISION_MODEL", "FIGURE_VISION_API_KEY")}
    try:
        _vision_settings(FIGURE_VISION_ENABLED=False)
        assert vision_configured() is False
    finally:
        _restore(originals)


def test_missing_model_or_key_leaves_the_stage_inert():
    originals = {n: getattr(settings, n) for n in (
        "FIGURE_VISION_ENABLED", "FIGURE_VISION_MODEL", "FIGURE_VISION_API_KEY")}
    try:
        _vision_settings(FIGURE_VISION_MODEL="")
        assert vision_configured() is False
        _vision_settings(FIGURE_VISION_API_KEY="")
        assert vision_configured() is False
        _vision_settings()
        assert vision_configured() is True
    finally:
        _restore(originals)


# --------------------------------------------------------------------------
# Targeting: only figures whose existing text is too thin to use
# --------------------------------------------------------------------------


def test_thin_figures_are_the_targets():
    """The gap vision fills is a raster diagram with no extractable text; a
    vector diagram already has its labels in the text layer."""
    assert needs_vision_read("") is True
    assert needs_vision_read("Output Add & Norm Feed Forward") is True
    assert needs_vision_read("x" * 400) is False


# --------------------------------------------------------------------------
# Parsing: tolerant of the shapes a reasoning model actually returns
# --------------------------------------------------------------------------


def test_plain_json_parses():
    labels, is_arch = parse_figure_read(
        json.dumps({"labels": ["Query Encoder", "Retriever"], "is_architecture": True})
    )
    assert labels == ["Query Encoder", "Retriever"]
    assert is_arch is True


def test_fenced_json_parses():
    """Reasoning models wrap JSON in a fenced block; discarding a successful
    read over formatting would waste the call."""
    labels, is_arch = parse_figure_read(
        '```json\n{"labels": ["Encoder", "Decoder"], "is_architecture": true}\n```'
    )
    assert labels == ["Encoder", "Decoder"]
    assert is_arch is True


def test_bare_list_parses():
    labels, is_arch = parse_figure_read('Here you go: ["Encoder"]\nThanks!')
    assert labels == ["Encoder"]
    assert is_arch is False


def test_empty_image_yields_no_labels():
    assert parse_figure_read('{"labels": [], "is_architecture": false}') == ([], False)


def test_unparseable_response_yields_nothing_rather_than_raising():
    """A malformed response must leave the figure as it was, which is the same
    state as having the feature switched off."""
    assert parse_figure_read("I cannot read this image.") == ([], False)
    assert parse_figure_read("") == ([], False)


def test_labels_join_as_newlines():
    assert join_labels(["A", "B"]) == "A\nB"


# --------------------------------------------------------------------------
# Rendering: a stored page + bbox is enough, no image on disk
# --------------------------------------------------------------------------


def test_crop_renders_from_page_and_bbox():
    """``image_path`` is never written, so rendering from the stored geometry is
    what makes the stage possible at all."""
    pymupdf = __import__("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    page.insert_text((40, 100), "Query Encoder", fontsize=18)
    path = "/tmp/_figure_reader_test.pdf"
    doc.save(path)
    doc.close()

    image = render_figure_crop(path, 1, [20.0, 60.0, 380.0, 140.0], dpi=150)
    assert image, "expected a rendered crop from stored page + bbox"
    assert image[:8] == b"\x89PNG\r\n\x1a\n"


def test_crop_returns_none_for_unusable_geometry():
    """A missing file, page or box skips one figure; it never raises, because a
    paper must not fail over an optional stage."""
    assert render_figure_crop(None, 1, [0, 0, 10, 10]) is None
    assert render_figure_crop("/nonexistent.pdf", 1, [0, 0, 10, 10]) is None
    assert render_figure_crop("/nonexistent.pdf", 1, None) is None
    assert render_figure_crop("/nonexistent.pdf", 1, [0, 0]) is None


# --------------------------------------------------------------------------
# The property that matters: read labels are verified like OCR, never for edges
# --------------------------------------------------------------------------

VISION_FIGURE = {
    "figure_key": "figure_1",
    "figure_number": 1,
    "page": 3,
    "caption": "Figure 1: The Transformer - model architecture.",
    "source_kind": "raster",
    "text_text": "",
    "ocr_text": "Output",
    "vision_text": "Query Encoder\nKey Encoder\nValue Encoder\nDot-Product Attention",
    "vision_status": "ok",
}


def _insight_with_graph(graph: ArchitectureGraph) -> PaperInsight:
    insight = PaperInsight(
        paper_id="p1", title="T", problem="p", research_question="q",
        key_idea="k", method="m", architecture="a",
    )
    insight.architecture_graph = graph
    return insight


def _graph(node_name: str, *, quote: str | None) -> ArchitectureGraph:
    return ArchitectureGraph(
        type="Transformer",
        nodes=[
            ArchitectureNode(
                id="n1",
                name=node_name,
                typology="encoder",
                quote=quote,
                source_type=EvidenceSourceType.FULL_TEXT,
                figure_id=None,
            )
        ],
        edges=[],
    )


def test_vision_text_participates_in_verification():
    """The read must reach the same bag OCR does, otherwise the stage would store
    labels nothing can verify against."""
    texts = _figure_ocr_texts([VISION_FIGURE])
    assert "Query Encoder" in texts["figure_1"]
    assert texts["figure_1"].count("\n") >= 4


def test_label_read_from_a_figure_verifies_a_component():
    """"Query Encoder" is in no text layer at all -- only the vision read found
    it -- and it still reaches component_verified, which is the whole point."""
    figure_index = {VISION_FIGURE["figure_key"]: VISION_FIGURE}
    texts = _figure_ocr_texts([VISION_FIGURE])
    graph = _graph("Query Encoder", quote=None)
    validate_insights(_insight_with_graph(graph), "paper text", [VISION_FIGURE])
    node = graph.nodes[0]
    assert node.figure_id == "figure_1"
    assert node.verification_status == VerificationStatus.COMPONENT_VERIFIED
    assert _check_figure_claim(None, "figure_1", figure_index, texts, name="Query Encoder") is None


def test_a_label_absent_from_the_read_is_not_verified():
    """Guarding the other direction: reading a figure does not license any name
    the model happens to produce."""
    graph = _graph("Quantum Teleportation Unit", quote=None)
    validate_insights(_insight_with_graph(graph), "paper text", [VISION_FIGURE])
    node = graph.nodes[0]
    assert node.figure_id is None
    assert node.verification_status == VerificationStatus.INFERRED


def test_vision_text_cannot_verify_an_edge():
    """Edges read the paper text and nothing else, so a diagram reading can never
    establish a connection -- the asymmetry that lets a vision read enrich a
    graph without letting it fabricate one."""
    graph = _graph("Query Encoder", quote=None)
    graph.nodes[0].source_type = EvidenceSourceType.FIGURE_OCR
    graph.nodes[0].figure_id = "figure_1"
    validate_insights(_insight_with_graph(graph), "paper text", [VISION_FIGURE])
    graph.edges.append(
        ArchitectureEdge(
            id="e1",
            source="n1",
            target="n1",
            relationship=ArchitectureRelationship.DATA_FLOW,
            # Every word of this edge is present in the figure read. It must still
            # be dropped: the quote is not in the paper text, and that is the only
            # thing an edge can be verified against.
            quote="Query Encoder feeds the Dot-Product Attention block",
        )
    )
    kept = _prune_unverified_graph(
        graph, "paper text", {"figure_1": VISION_FIGURE}, _figure_ocr_texts([VISION_FIGURE])
    )
    assert kept is not None
    assert kept.edges == [], "an edge verified only by figure text must be dropped"

# --- Prose recovery ----------------------------------------------------
# The NVIDIA vision endpoint accepts response_format=json_schema, answers HTTP
# 200, and ignores it -- replying in prose instead. Verified live against
# meta/llama-3.2-11b-vision-instruct. Without this, every successful read on that
# provider was parsed as "no labels" and thrown away, and the stage would look
# enabled while producing nothing.

_NVIDIA_PROSE = (
    "The text labels drawn inside the figure, in reading order, are:\n\n"
    "1. Query Encoder\n"
    "2. Key Encoder\n"
    "3. Value Encoder\n"
    "4. Dot-Product Attention"
)


def test_numbered_prose_from_a_provider_that_ignores_the_schema_is_recovered():
    labels, is_architecture = parse_figure_read(_NVIDIA_PROSE)
    assert labels == [
        "Query Encoder",
        "Key Encoder",
        "Value Encoder",
        "Dot-Product Attention",
    ]
    # Prose carries no architecture flag; unknown must not become True.
    assert is_architecture is False


def test_bulleted_prose_is_recovered():
    labels, _ = parse_figure_read("Labels:\n- Query Encoder\n- Value Encoder")
    assert labels == ["Query Encoder", "Value Encoder"]


def test_prose_without_a_list_still_yields_nothing():
    assert parse_figure_read("There are no readable labels in this figure.") == ([], False)


def test_strict_json_still_wins_over_the_prose_fallback():
    labels, is_architecture = parse_figure_read(
        '{"labels": ["A", "B"], "is_architecture": true}'
    )
    assert labels == ["A", "B"]
    assert is_architecture is True


def test_bare_array_still_parses():
    assert parse_figure_read('["A", "B"]') == (["A", "B"], False)


def test_fenced_json_still_parses():
    assert parse_figure_read('```json\n{"labels": ["A"]}\n```') == (["A"], False)


def test_empty_response_is_not_degenerate_into_a_list():
    assert parse_figure_read("") == ([], False)


# --- The orchestration pass --------------------------------------------

def _figure(**over):
    base = {
        "page": 1,
        "bbox": [0.0, 0.0, 10.0, 10.0],
        "text_text": "",
        "ocr_text": "",
        "caption": "",
        "vision_text": "",
    }
    base.update(over)
    return base


@pytest.mark.asyncio
async def test_vision_pass_is_inert_when_disabled(monkeypatch):
    monkeypatch.setattr(settings, "FIGURE_VISION_ENABLED", False)
    parsed = {"figures": [_figure()]}
    assert await enrich_figures_with_vision(parsed, "/nonexistent.pdf") == 0
    assert parsed["figures"][0]["vision_text"] == ""


@pytest.mark.asyncio
async def test_vision_pass_is_inert_without_a_usable_pdf(monkeypatch):
    monkeypatch.setattr(settings, "FIGURE_VISION_ENABLED", True)
    monkeypatch.setattr(settings, "FIGURE_VISION_MODEL", "m")
    monkeypatch.setattr(settings, "FIGURE_VISION_API_KEY", "k")
    parsed = {"figures": [_figure()]}
    assert await enrich_figures_with_vision(parsed, None) == 0
    assert await enrich_figures_with_vision(parsed, "/nope/missing.pdf") == 0


@pytest.mark.asyncio
async def test_vision_pass_skips_figures_with_enough_stored_text(monkeypatch):
    monkeypatch.setattr(settings, "FIGURE_VISION_ENABLED", True)
    monkeypatch.setattr(settings, "FIGURE_VISION_MODEL", "m")
    monkeypatch.setattr(settings, "FIGURE_VISION_API_KEY", "k")
    monkeypatch.setattr(settings, "FIGURE_VISION_MIN_TEXT_CHARS", 400)
    calls: list[int] = []

    async def _never(image):
        calls.append(1)
        return ["X"], True

    monkeypatch.setattr(figure_reader, "read_figure_labels", _never)
    monkeypatch.setattr(figure_reader, "render_figure_crop", lambda *a, **k: b"png")
    parsed = {"figures": [_figure(text_text="y" * 500)]}
    assert await enrich_figures_with_vision(parsed, "p.pdf") == 0
    assert calls == [], "a figure with usable text must not spend a vision call"
    assert parsed["figures"][0]["vision_status"] == "skipped"


@pytest.mark.asyncio
async def test_vision_pass_writes_labels_for_a_thin_figure(monkeypatch):
    monkeypatch.setattr(settings, "FIGURE_VISION_ENABLED", True)
    monkeypatch.setattr(settings, "FIGURE_VISION_MODEL", "vision-model-x")
    monkeypatch.setattr(settings, "FIGURE_VISION_API_KEY", "k")
    monkeypatch.setattr(settings, "FIGURE_VISION_MIN_TEXT_CHARS", 400)

    async def _read(image):
        return ["Query Encoder", "Value Encoder"], True

    monkeypatch.setattr(figure_reader, "read_figure_labels", _read)
    monkeypatch.setattr(figure_reader, "render_figure_crop", lambda *a, **k: b"png")
    parsed = {"figures": [_figure()]}

    assert await enrich_figures_with_vision(parsed, "p.pdf") == 1
    fig = parsed["figures"][0]
    assert fig["vision_text"] == "Query Encoder\nValue Encoder"
    assert fig["vision_status"] == "ok"
    assert fig["vision_model"] == "vision-model-x"


@pytest.mark.asyncio
async def test_vision_pass_records_an_empty_read_instead_of_claiming_success(monkeypatch):
    monkeypatch.setattr(settings, "FIGURE_VISION_ENABLED", True)
    monkeypatch.setattr(settings, "FIGURE_VISION_MODEL", "m")
    monkeypatch.setattr(settings, "FIGURE_VISION_API_KEY", "k")

    async def _read(image):
        return [], False

    monkeypatch.setattr(figure_reader, "read_figure_labels", _read)
    monkeypatch.setattr(figure_reader, "render_figure_crop", lambda *a, **k: b"png")
    parsed = {"figures": [_figure()]}

    assert await enrich_figures_with_vision(parsed, "p.pdf") == 0
    assert parsed["figures"][0]["vision_status"] == "empty"
    assert parsed["figures"][0]["vision_text"] == ""


@pytest.mark.asyncio
async def test_vision_pass_records_a_missing_crop(monkeypatch):
    monkeypatch.setattr(settings, "FIGURE_VISION_ENABLED", True)
    monkeypatch.setattr(settings, "FIGURE_VISION_MODEL", "m")
    monkeypatch.setattr(settings, "FIGURE_VISION_API_KEY", "k")
    monkeypatch.setattr(figure_reader, "render_figure_crop", lambda *a, **k: None)
    parsed = {"figures": [_figure()]}
    assert await enrich_figures_with_vision(parsed, "p.pdf") == 0
    assert parsed["figures"][0]["vision_status"] == "no_crop"


@pytest.mark.asyncio
async def test_vision_pass_honours_the_per_paper_figure_cap(monkeypatch):
    monkeypatch.setattr(settings, "FIGURE_VISION_ENABLED", True)
    monkeypatch.setattr(settings, "FIGURE_VISION_MODEL", "m")
    monkeypatch.setattr(settings, "FIGURE_VISION_API_KEY", "k")
    monkeypatch.setattr(settings, "FIGURE_VISION_MAX_FIGURES", 2)
    calls: list[int] = []

    async def _read(image):
        calls.append(1)
        return ["N"], True

    monkeypatch.setattr(figure_reader, "read_figure_labels", _read)
    monkeypatch.setattr(figure_reader, "render_figure_crop", lambda *a, **k: b"png")
    parsed = {"figures": [_figure() for _ in range(5)]}

    assert await enrich_figures_with_vision(parsed, "p.pdf") == 2
    assert len(calls) == 2, "the cap must bound vision calls per paper"


@pytest.mark.asyncio
async def test_vision_pass_ignores_a_malformed_figure_list(monkeypatch):
    monkeypatch.setattr(settings, "FIGURE_VISION_ENABLED", True)
    monkeypatch.setattr(settings, "FIGURE_VISION_MODEL", "m")
    monkeypatch.setattr(settings, "FIGURE_VISION_API_KEY", "k")
    assert await enrich_figures_with_vision({"figures": "nope"}, "p.pdf") == 0
    assert await enrich_figures_with_vision({}, "p.pdf") == 0
