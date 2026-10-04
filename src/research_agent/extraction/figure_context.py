"""Figure context: turn stored figures into an evidence source for extraction.

The extraction prompt is given a text digest plus a bounded figure-context
block. Everything in that block is labelled with where it came from, so the
model can cite a figure label and the validator can check the citation against
the stored record instead of against the text layer.

What this module deliberately does NOT do is turn figure labels into a graph.
OCR returns a bag of labels with no arrows, so ``"Multi-Head Attention"`` and
``"Feed Forward"`` appearing in the same diagram says nothing about their
order or connection. Components may be sourced from figures; relationships
must come from the paper's own prose, or they stay unverified.
"""

from __future__ import annotations

import logging
import re

from research_agent.config.settings import settings

_log = logging.getLogger(__name__)

# Captions that describe a system rather than a result. Used to rank which
# figures are worth spending the context budget on — a paper's first
# architecture figure outranks a page of benchmark plots.
_ARCHITECTURE_CAPTION_RE = re.compile(
    r"\b(architect(?:ure|ural)?|framework|overview|pipeline|"
    r"illustrat\w*\s+(?:of|the)\s+(?:our|the)\s+model|"
    r"model|design|module|network|block|schematic|diagram)\b",
    re.IGNORECASE,
)
# Captions that are unambiguously about measurements, not structure.
_RESULT_CAPTION_RE = re.compile(
    r"\b(accuracy|performance|bleu|score|results?|comparison|ablation|"
    r"training loss|curve|heatmap|attention map|distribution|histogram|"
    r"error|perplexity|benchmark)\b",
    re.IGNORECASE,
)
_NOUN_RE = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")
# A vector region can clip body prose ("It | is | in | this | spirit"), so a
# label has to look like a name: a few words, capitalised, no sentence verbs.
_PROSE_VERB_RE = re.compile(
    r"^\s*(is|are|was|were|be|been|the|a|an|and|or|but|if|of|to|in|on|for|"
    r"with|that|this|these|those|will|would|can|could|may|might|we|our|it|he|"
    r"she|they|them|then|than|when|while|which|who|whom|whose|from|by|as)\b",
    re.IGNORECASE,
)

MAX_FIGURES_IN_CONTEXT = 3
MAX_LABELS_PER_FIGURE = 14
MAX_LABEL_CHARS = 60
# Cap on the raw OCR text persisted per figure. The measured acceptance figure
# yields ~310 chars; a dense results plot can exceed 10k of axis labels, which
# is noise for architecture purposes and pure storage cost.
MAX_OCR_TEXT_CHARS = 4000
# Shortest word salvaged from a mangled OCR line. Six characters is a measured
# bar, not a guess: it keeps "Positional" and "Encoding" while dropping the
# mid-word fragments a column boundary produces ("Posit", "Enco") and the
# glyph misreads ("Gada", "Nom", "eel").
MIN_SALVAGED_WORD_CHARS = 6


def _caption_is_architecture(caption: str) -> bool:
    if not caption:
        return False
    if _RESULT_CAPTION_RE.search(caption):
        return False
    return bool(_ARCHITECTURE_CAPTION_RE.search(caption))


def clean_ocr_labels(text: str) -> list[str]:
    """Split OCR output into candidate block labels.

    Tesseract returns a figure in reading order, which for a two-column diagram
    interleaves the left and right halves: the Attention figure yields
    ``"Add & Norm"`` cleanly but also ``"Multi- Head Multi-Head"`` where the
    encoder and decoder labels collide on one line, and ``"Posit"`` /
    ``"Enco"`` / ``"ional A) Positional"`` where a word is cut by the column
    boundary.

    Two conservative passes recover usable labels without pretending to
    reconstruct the figure:

    1. whole lines that already read as labels (so "Add & Norm" survives);
    2. individual name-like words from the remaining lines, which recovers
       "Positional" and "Encoding" out of the mangled pair without inventing a
       reading order.

    Every result is a substring of the stored OCR text, so a label proposed
    from here can be verified against the record that produced it. Nothing here
    asserts any relationship between the labels.
    """
    if not text:
        return []
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    labels: list[str] = []
    for line in lines:
        if "|" in line or _is_interleaved(line):
            # Two diagram columns collided onto one line, or a row label picked
            # up a border glyph. Salvage the name-like words instead.
            _salvage_words(line, labels)
            continue
        if _is_ocr_line_label(line):
            _add(labels, line)
            continue
        # Mid-word-cut line: salvage the name-like words only.
        _salvage_words(line, labels)
    return labels


def _salvage_words(line: str, labels: list[str]) -> None:
    # A border rule that OCR read as "|" splits one label across a row
    # ("Nx | Gada Nom]"). Split on the rule too, so the fragments either side
    # are still offered as candidates.
    split_on = r"[\s;|·]+" if "|" in line else r"[\s;]+"
    for word in re.split(split_on, line):
        word = word.strip(" -_·•|()[]{}\"'.,:;")
        if not word or not any(c.isalpha() for c in word):
            continue
        if len(word) >= MIN_SALVAGED_WORD_CHARS and _looks_like_name(word):
            _add(labels, word)


def _is_ocr_line_label(line: str) -> bool:
    """Accept a whole OCR line as one block label.

    A multi-word line is taken as-is ("Add & Norm Masked"). A single-word line
    must clear the same six-character bar as a salvaged word, which is what
    separates a real label ("Output", "Linear") from the fragments a column
    boundary leaves behind ("Posit", "Enco").
    """
    if not _is_label_candidate(line):
        return False
    if len(line.split()) == 1:
        return len(line) >= MIN_SALVAGED_WORD_CHARS and _looks_like_name(line)
    return True


def _is_interleaved(line: str) -> bool:
    """True when one OCR row holds two colliding copies of the same label.

    "Multi- Head Multi-Head" is the encoder and decoder attention labels landing
    in one row: "Multi-" is a broken copy of the "Multi-Head" beside it, and the
    real label is the intact one.
    """
    tokens = [t for t in re.split(r"\s+", line) if t]
    if len(tokens) < 2:
        return False

    def norm(token: str) -> str:
        return re.sub(r"[^a-z0-9]", "", token.lower())

    normalized = [norm(t) for t in tokens]
    if len(set(normalized)) < len(normalized):
        return True
    # A token that is only a prefix of another token is the same collision with
    # the copy hyphenated rather than duplicated.
    for i, token in enumerate(normalized):
        if not token:
            continue
        for j, other in enumerate(normalized):
            if i != j and len(token) < len(other) and other.startswith(token) and len(token) >= 3:
                return True
    return False


def _add(labels: list[str], label: str) -> None:
    """Append a label unless it is already present.

    Compared case-insensitively and ignoring internal whitespace, because OCR of
    the same block on two rows of a two-column figure comes back as "Add & Norm"
    and "add  & norm" — two spellings of one label, and counting them twice
    would read as two components where the figure has one.
    """
    key = _label_key(label)
    if any(_label_key(existing) == key for existing in labels):
        return
    labels.append(label)


def _label_key(label: str) -> str:
    """Identity of a label for deduplication.

    Whitespace and case are ignored, and so is the space after a trailing
    hyphen: Tesseract breaks one block name across a column and returns the
    halves as "Multi-Head" and "Multi- Head", which are one label, not two.
    """
    collapsed = re.sub(r"\s+", " ", label).strip().lower()
    return re.sub(r"-\s+", "-", collapsed)


def _looks_like_name(text: str) -> bool:
    """A single word that reads as a component name, not OCR noise.

    Requires a capital or an internal capital, and rejects the visually
    confusable fragments Tesseract emits from dense diagram text ("Gada",
    "Nom", "CS", "OLY").
    """
    if len(text) < MIN_SALVAGED_WORD_CHARS:
        return False
    letters = [c for c in text if c.isalpha()]
    if len(letters) < MIN_SALVAGED_WORD_CHARS:
        return False
    if not (text[0].isupper() or any(c.isupper() for c in text[1:])):
        return False
    # Consonants only, no vowels: a misread glyph, not a word.
    return any(c in "aeiouAEIOU" for c in letters)


def _is_label_candidate(label: str) -> bool:
    label = label.strip()
    if not label or len(label) > MAX_LABEL_CHARS:
        return False
    # Page numbers, axis ticks, and stray glyphs are not components.
    if not _NOUN_RE.search(label):
        return False
    stripped = label.strip(" -_·•|()[]{}\"'")
    if len(stripped) < 3 or stripped.isdigit():
        return False
    if _PROSE_VERB_RE.match(stripped):
        return False
    # A drawn block name is a short phrase; a line of running text is not.
    return len(label.split()) <= 5


def _vector_labels(text: str) -> list[str]:
    """Label candidates from a vector figure's text-layer lines."""
    return [line.strip() for line in text.splitlines() if _is_label_candidate(line)]


def _coerce_figures(figures: list | None) -> list[dict]:
    """Keep only dict entries.

    Stored figure rows are trusted in normal operation, but this module runs
    inside the extraction call: a malformed row must cost the paper its figure
    context, never raise and fail the whole analysis.
    """
    return [f for f in (figures or []) if isinstance(f, dict)]


def figure_labels(figure: dict) -> tuple[list[str], str]:
    """The labels a figure offers, and the source type that produced them.

    Text-layer (vector) labels are preferred and reported as ``full_text``
    because they are verbatim source text and therefore text-verifiable. OCR
    labels are reported as ``figure_ocr``: genuinely absent from the text
    layer, so they need their own evidence source.
    """
    if not isinstance(figure, dict):
        return [], ""
    text_labels = _vector_labels(figure.get("text_text") or "")
    if text_labels:
        return text_labels[:MAX_LABELS_PER_FIGURE], "full_text"
    ocr_labels = clean_ocr_labels(figure.get("ocr_text") or "")
    if ocr_labels:
        return ocr_labels[:MAX_LABELS_PER_FIGURE], "figure_ocr"
    return [], ""


def _distinct_label_families(labels: list[str]) -> int:
    """How many genuinely different labels a figure offers.

    Chart axes are labelled "Series 0", "Series 1", ... "Series 11" — twelve
    strings naming one thing. Counting them by string would let a results plot
    outrank the architecture figure it appears next to, so labels that differ
    only by a trailing number or letter collapse to one.
    """
    families: set[str] = set()
    for label in labels:
        base = re.sub(r"\s*\d+\s*$", "", label.strip())
        base = re.sub(r"[^a-z]+$", "", base.lower())
        families.add(base or label.strip().lower())
    return len(families)


def _looks_like_labels(labels: list[str]) -> bool:
    """True when a figure's clipped text reads as drawn labels, not prose.

    A vector region is a bounding box, so a clip catches neighbouring body text.
    The measured tell is casing: a real block name is Title Case ("MLP",
    "Transformer Encoder", "Patch + Position"), whereas a sentence fragment
    from running text is lower case ("spirit", "governments", "passed"). The
    Attention paper's appendix heat-map pages score near zero on this and are
    correctly ranked below the real architecture figures.
    """
    if not labels:
        return False
    titled = sum(
        1
        for label in labels
        if any(word[:1].isupper() for word in re.split(r"\s+", label) if word[:1].isalpha())
    )
    return titled / len(labels) >= 0.5


def _score_figure(figure: dict, position: int) -> int:
    """Rank a figure's usefulness as architecture evidence."""
    score = 0
    caption = figure.get("caption") or ""
    if _caption_is_architecture(caption):
        score += 100
    labels, source = figure_labels(figure)
    # Labels are the point; a figure with none contributes only its caption.
    # Distinct families, not raw count, so an axis of twelve "Series N" ticks
    # does not outweigh a real block diagram.
    score += min(_distinct_label_families(labels), MAX_LABELS_PER_FIGURE) * 4
    if source == "figure_ocr":
        # Raster labels are the rare, high-value case: they are information the
        # text layer genuinely cannot provide. Weighted above any single
        # text-layer label because a vector figure's labels are already in the
        # digest the model was given.
        score += 40
    if not _looks_like_labels(labels):
        # Prose caught by the clip, not a drawn diagram.
        score -= 40
    if figure.get("page") == 1 or position == 0:
        score += 15
    elif position <= 2:
        score += 8
    if len(caption) > 0:
        score += 3
    return score


def select_figures(figures: list[dict], limit: int | None = None) -> list[dict]:
    """Pick the figures most worth putting in the extraction prompt."""
    budget = limit if limit is not None else MAX_FIGURES_IN_CONTEXT
    scored = []
    for position, figure in enumerate(_coerce_figures(figures)):
        labels, _ = figure_labels(figure)
        if not labels and not (figure.get("caption") or ""):
            continue
        scored.append((_score_figure(figure, position), position, figure))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [figure for _, _, figure in scored[:budget]]


def build_figure_context(figures: list[dict] | None) -> str:
    """Render a bounded, provenance-labelled figure block for the prompt.

    Empty when there is nothing to say — a text-only paper must see exactly the
    prompt it saw before, rather than an empty section that invites the model
    to speculate about figures that do not exist.
    """
    figures = _coerce_figures(figures)
    selected = select_figures(figures)
    if not selected:
        return ""

    blocks: list[str] = []
    for figure in selected:
        labels, source = figure_labels(figure)
        page = figure.get("page")
        key = figure.get("figure_key") or f"p{page}"
        lines = [f"[{key} | p.{page}]"]
        if figure.get("caption"):
            lines.append(f"caption: {figure['caption']}")
        if labels:
            origin = "drawn labels (text layer)" if source == "full_text" else "OCR of drawn labels"
            lines.append(f"{origin}: {'; '.join(labels)}")
        blocks.append("\n".join(lines))
    body = "\n\n".join(blocks)

    header = (
        "Figure labels below were read from diagrams in this paper, so they are "
        "the paper's own words and you may quote them as a component's name. A "
        "label proves only that a block with that name is drawn: it does not "
        "tell you order, direction, connection, or stage. Never derive an edge "
        "or a topology from these labels — take every relationship from the "
        "prose text and cite a verbatim quote from it."
    )
    text = f"{header}\n\n{body}"
    if len(text) > settings.FIGURE_CONTEXT_CHAR_BUDGET:
        # The budget governs the figure payload. The header is fixed overhead and
        # is never trimmed, because a shortened "never derive an edge from these
        # labels" is precisely the wording that would permit the mistake this
        # header exists to prevent.
        text = _fit_whole_figures(header, blocks, settings.FIGURE_CONTEXT_CHAR_BUDGET)
    return text


def _fit_whole_figures(header: str, blocks: list[str], budget: int) -> str:
    """Pack as many whole figure blocks into the budget as will fit.

    Only whole blocks are included. A figure cut in half would present its last
    surviving label as if it were the complete set, and a caption sliced
    mid-word is worse than no figure at all. When even the first figure does not
    fit, the model is told there is nothing to show rather than shown a fragment.
    """
    kept: list[str] = []
    used = 0
    for block in blocks:
        cost = len(block) + (2 if kept else 0)
        if used + cost > budget:
            break
        kept.append(block)
        used += cost
    if not kept:
        return f"{header}\n\n[no figure fit the context budget]"
    suffix = "\n[figure list truncated]" if len(kept) < len(blocks) else ""
    return f"{header}\n\n" + "\n\n".join(kept) + suffix


def figure_by_key(figures: list[dict] | None) -> dict[str, dict]:
    """Index stored figures by their key, for provenance validation."""
    return {
        str(f["figure_key"]): f
        for f in _coerce_figures(figures)
        if f.get("figure_key")
    }
