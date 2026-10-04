"""Unit tests for figure detection, OCR label extraction, and prompt context.

These cover the parts of the pipeline that decide *what the model is shown*.
That decision is load-bearing for honesty: whatever reaches the prompt becomes
something the model may quote, so a chart's axis labels or a paragraph caught by
a bounding box must never arrive labelled as components.
"""

import pytest

from research_agent.extraction.figure_context import (
    build_figure_context,
    clean_ocr_labels,
    figure_by_key,
    figure_labels,
    select_figures,
)
from research_agent.extraction.figures import _is_label_like, _label_density

# --------------------------------------------------------------------------
# Label cleanup: measured against real Tesseract output from 1706.03762
# --------------------------------------------------------------------------

# Verbatim Tesseract output for the Attention paper's Figure 1 at 300 DPI,
# copied from the measured run. The two-column diagram interleaves in reading
# order, so each row carries fragments of both halves, and a column edge cuts
# words in half ("Posit", "Enco") or prepends one ("ional A) Positional").
ATTENTION_OCR = """Output
Probabilities
Add & Norm
Add & Norm
Nx | Gada Nom]
Enco
Feed Forward
Posit
Multi- Head Multi-Head
Add & Norm Masked
Multi- Head
Attention
ding CS OLY Encoding
Feed Forward
Inputs Outputs
(shifted right)
Add & Norm
Multi- Head
Attention
"""

# The lines a reader would call a component name, recovered from the above.
RECOVERABLE = {"Output", "Probabilities", "Add & Norm", "Feed Forward", "Attention"}


def test_ocr_labels_recover_the_component_names():
    labels = clean_ocr_labels(ATTENTION_OCR)
    # Every block name a reader needs, recovered from the interleaved output.
    assert RECOVERABLE <= set(labels)
    # "Multi- Head Multi-Head" is the encoder and decoder attention labels
    # colliding in one row; the intact copy is the label, not the pair.
    assert "Multi-Head" in labels
    assert not any(label.count("Multi-") > 1 for label in labels)
    # "Multi- Head" alone is the broken half of that same collision.
    assert "Multi- Head" not in labels


def test_ocr_labels_drop_column_boundary_fragments():
    """The measured bar: six characters. "Posit" and "Enco" are words cut by a
    column edge, and a label list is not the place for a fragment that could be
    quoted back as if it were the component's name."""
    labels = clean_ocr_labels(ATTENTION_OCR)
    assert "Posit" not in labels
    assert "Enco" not in labels
    assert not {"Gada", "Nom", "eel", "CS", "OLY"} & set(labels)


def test_ocr_labels_deduplicate_repeated_blocks():
    """The figure genuinely contains two "Add & Norm" and two "Multi-Head
    Attention" blocks. Listing each twice would read as four components, so the
    label list is deduplicated; the repeat count is a separate field."""
    labels = clean_ocr_labels(ATTENTION_OCR)
    assert labels.count("Add & Norm") == 1
    assert len(labels) == len(set(labels))


def test_ocr_labels_are_case_insensitive_for_dedup():
    assert clean_ocr_labels("Add & Norm\nadd & norm\nADD & NORM") == ["Add & Norm"]


def test_figure_labels_prefers_ocr_when_the_text_layer_is_empty():
    figure = {"text_text": "", "ocr_text": "Feed Forward\nAdd & Norm"}
    labels, source = figure_labels(figure)
    assert source == "figure_ocr"
    assert "Feed Forward" in labels


def test_figure_labels_use_text_layer_when_it_has_content():
    """A vector figure's labels are verbatim text-layer strings, so they need no
    OCR and are reported as full_text."""
    figure = {"text_text": "MLP\nHead\nPatch + Position", "ocr_text": ""}
    labels, source = figure_labels(figure)
    assert source == "full_text"
    assert labels == ["MLP", "Head", "Patch + Position"]


def test_figure_with_no_usable_text_reports_no_source():
    labels, source = figure_labels({"text_text": "", "ocr_text": ""})
    assert labels == []
    assert source == ""


# --------------------------------------------------------------------------
# Vector regions: distinguishing a diagram from a paragraph with a chart in it
# --------------------------------------------------------------------------


def test_is_label_like_rejects_prose():
    assert not _is_label_like("The Law will never be defeated by the law of man")
    assert not _is_label_like("We evaluate on the ImageNet benchmark,")
    assert not _is_label_like("it.")


def test_is_label_like_accepts_block_names():
    assert _is_label_like("MLP")
    assert _is_label_like("Transformer Encoder")
    assert _is_label_like("Patch + Position")
    assert _is_label_like("Prevent from attending")


def test_label_density_separates_diagram_from_prose():
    """The Attention paper's appendix heat-map pages clip a paragraph of running
    text through their artwork. Requiring half the clipped lines to be labels is
    what keeps them out of the figure store."""
    prose = ["The Law will never be", "defeated by the law of", "man for all time"]
    diagram = ["MLP", "Transformer Encoder", "Patch + Position", "Head", "Class"]
    assert _label_density(0, len(prose)) < 0.5
    assert _label_density(len(diagram), len(diagram)) >= 0.5


# --------------------------------------------------------------------------
# Context assembly: bounded, provenance-labelled, ranked
# --------------------------------------------------------------------------


def _fig(key, caption="", labels=None, ocr=None, page=1):
    return {
        "figure_key": key,
        "page": page,
        "caption": caption,
        "source_kind": "raster",
        "text_text": "\n".join(labels) if labels else "",
        "ocr_text": ocr or "",
    }


def test_context_marks_ocr_labels_as_untrusted_for_topology():
    context = build_figure_context(
        [_fig("figure_1", "Figure 1: The Transformer - model architecture.", ocr=ATTENTION_OCR)]
    )
    assert "figure_1" in context
    assert "Add & Norm" in context
    # The instruction that keeps the model honest must be present, since it is
    # the only thing stopping it from reading arrows off a list of labels.
    assert "does not tell you" in context
    assert "Never derive an edge" in context


def test_context_is_empty_and_cheap_for_a_text_only_paper():
    assert build_figure_context([]) == ""
    assert build_figure_context(None) == ""


def test_context_respects_its_figure_payload_budget(monkeypatch):
    """The budget bounds the figure payload; the safety header is fixed
    overhead and is never trimmed."""
    from research_agent.config.settings import settings
    from research_agent.extraction import figure_context as fc

    monkeypatch.setattr(settings, "FIGURE_CONTEXT_CHAR_BUDGET", 400)
    context = fc.build_figure_context(
        [
            _fig(f"figure_{i}", f"Figure {i}: a diagram of the model.", ocr=ATTENTION_OCR)
            for i in range(1, 6)
        ]
    )
    header, _, body = context.partition("\n\n")
    assert len(body) <= 400 + len("\n[figure list truncated]")
    # The safety instruction survives intact, whatever the budget.
    assert "Never derive an edge" in header


def test_context_truncates_at_a_figure_boundary(monkeypatch):
    """Truncation must not leave half a figure looking complete."""
    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "FIGURE_CONTEXT_CHAR_BUDGET", 600)
    figures = [
        _fig(f"figure_{i}", f"Figure {i}: model overview.", ocr=ATTENTION_OCR) for i in range(1, 8)
    ]
    context = build_figure_context(figures)
    assert "[figure list truncated]" in context
    _, _, body = context.partition("\n\n")
    for block in body.split("\n\n"):
        if block.startswith("[figure list truncated]"):
            continue
        # A whole block always ends on its last label line, never mid-word.
        assert "labels:" in block, block
        assert not block.endswith(" ")


def test_context_refuses_to_show_a_partial_figure(monkeypatch):
    """When not even one figure fits, say so. A caption sliced in half of a word
    is worse than telling the model there is no figure context."""
    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "FIGURE_CONTEXT_CHAR_BUDGET", 120)
    context = build_figure_context(
        [_fig("figure_1", "Figure 1: The Transformer - model architecture.", ocr=ATTENTION_OCR)]
    )
    assert "[no figure fit the context budget]" in context
    assert "architecture." not in context.split("[no figure")[0].split("verbatim quote")[-1]


def test_select_figures_prefers_architecture_figures_over_plots():
    figures = [
        _fig("p2:vector:1", "Figure 2: training loss curves on the benchmark.", labels=["epoch", "loss"], page=2),
        _fig("figure_1", "Figure 1: The Transformer - model architecture.", ocr=ATTENTION_OCR, page=3),
    ]
    selected = select_figures(figures)
    assert selected[0]["figure_key"] == "figure_1"


def test_select_figures_keeps_raster_labels_ahead_of_longer_vector_ones():
    """OCR labels are information the text layer genuinely lacks, so a raster
    architecture figure outranks a text-backed chart with more labels."""
    figures = [
        _fig("p5:vector:1", "Figure 5: results.", labels=[f"Series {i}" for i in range(12)]),
        _fig("figure_3", "Figure 3: scaled dot-product attention.", ocr="Scaled Dot-Product Attention"),
    ]
    assert select_figures(figures)[0]["figure_key"] == "figure_3"


def test_figure_by_key_indexes_for_provenance_checks():
    index = figure_by_key([_fig("figure_1"), _fig("figure_2")])
    assert set(index) == {"figure_1", "figure_2"}
    assert figure_by_key(None) == {}


def test_select_figures_drops_figures_with_neither_labels_nor_caption():
    figures = [_fig("p9:vector:1", ""), _fig("figure_1", "Figure 1: the model.", ocr="Feed Forward")]
    assert [f["figure_key"] for f in select_figures(figures)] == ["figure_1"]


@pytest.mark.parametrize(
    "bad",
    [None, {}, {"figure_key": "x"}, "not a dict", 42],
)
def test_detector_output_shapes_do_not_break_context(bad):
    """Storage can hand back anything; a malformed figure degrades to less
    context, never an exception inside the extraction call."""
    assert isinstance(build_figure_context([bad]), str)
    assert isinstance(select_figures([bad]), list)


# --------------------------------------------------------------------------
# Wrapped block labels
# --------------------------------------------------------------------------

# Boxes below are (x, y, w, h) in pixels at 300 dpi, taken from the Attention
# paper's Figure 1, so the merge rule is pinned to real measurements.
FEED = (1075, 410, 65, 24)
FORWARD = (1053, 449, 109, 24)
MULTI_HEAD = (1034, 599, 147, 24)
ATTENTION = (1046, 637, 121, 24)
ADD_NORM_ABOVE_FF = (1022, 355, 169, 23)
ENCODER_COL_NORM = (697, 799, 171, 24)
DECODER_COL_MASKED = (1055, 796, 105, 49)


def test_wrapped_label_is_rejoined_into_the_name_the_paper_uses():
    from research_agent.extraction.figures import _join_wrapped

    labels = _join_wrapped([("Feed", FEED), ("Forward", FORWARD)])
    # "Feed Forward" is the paper's own two-line block name. Reporting the
    # component as "Forward" would be a name the paper never uses.
    assert labels == ["Feed Forward"]


def test_wrapped_label_rejoining_also_fixes_multi_head_attention():
    from research_agent.extraction.figures import _join_wrapped

    assert _join_wrapped([("Multi-Head", MULTI_HEAD), ("Attention", ATTENTION)]) == [
        "Multi-Head Attention"
    ]


def test_separate_blocks_are_not_merged_despite_matching_centre():
    """Two blocks can share a centre x in a symmetric diagram. The vertical gap
    is what separates them: a box border sits between, so the gap is larger."""
    from research_agent.extraction.figures import _join_wrapped

    labels = _join_wrapped([("Add & Norm", ADD_NORM_ABOVE_FF), ("Feed", FEED)])
    assert labels == ["Add & Norm", "Feed"]


def test_different_columns_are_never_merged():
    from research_agent.extraction.figures import _join_wrapped

    labels = _join_wrapped([("Add & Norm", ENCODER_COL_NORM), ("Masked", DECODER_COL_MASKED)])
    assert labels == ["Add & Norm", "Masked"]


def test_three_wrapped_lines_collapse_to_one_label():
    from research_agent.extraction.figures import _join_wrapped

    lines = [("Scale", (100, 10, 80, 20)), ("Dot-", (90, 35, 100, 20)), ("Product", (95, 60, 90, 20))]
    assert _join_wrapped(lines) == ["Scale Dot- Product"]


def test_empty_word_boxes_do_not_crash_the_ocr_path():
    from research_agent.extraction.figures import _ocr_label_lines

    class FakePytesseract:
        Output = type("Output", (), {"DICT": "dict"})

        def image_to_data(self, image, output_type=None):
            return {"text": ["", "  "], "conf": ["-1", "30"], "left": [0, 0], "top": [0, 0],
                    "width": [0, 0], "height": [0, 0], "block_num": [0, 0],
                    "par_num": [0, 0], "line_num": [0, 0]}

        def image_to_string(self, image):
            return "\nAdd & Norm\nFeed\nForward\n"

    # No word boxes survive: fall back to plain text instead of losing the figure.
    assert _ocr_label_lines(FakePytesseract(), object()) == ["Add & Norm", "Feed", "Forward"]


def test_wrapped_label_survives_context_cleanup_for_the_acceptance_paper():
    from research_agent.extraction.figure_context import clean_ocr_labels

    raw = "Output\nAdd & Norm\nFeed Forward\nMulti-Head Attention\nEmbedding"
    labels = clean_ocr_labels(raw)
    assert "Feed Forward" in labels
    assert "Multi-Head Attention" in labels
    # The joined name must stay a single label, not be re-split into fragments.
    assert "Forward" not in labels


def test_off_centre_stray_fragment_does_not_join_a_wrapped_label():
    """A 41px-off-centre fragment must not attach itself to a real label. The
    acceptance figure's "Multi-Head Attention" is followed by such a fragment."""
    from research_agent.extraction.figures import _join_wrapped

    ATTENTION_LINE = (1046, 637, 121, 24)
    STRAY = (1023, 677, 84, 33)
    assert _join_wrapped([("Multi-Head", MULTI_HEAD), ("Attention", ATTENTION_LINE), ("a,", STRAY)]) == [
        "Multi-Head Attention",
        "a,",
    ]
