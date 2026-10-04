"""Figure detection: locate diagrams, attach their captions, read their labels.

A figure is the one part of a paper that carries evidence the text layer
cannot supply. In "Attention Is All You Need" the strings "Add & Norm",
"Feed Forward" and "Positional Encoding" are drawn inside Figure 1 as pixels —
they appear nowhere in the extracted text, so no amount of text analysis can
recover the component vocabulary of the architecture.

Two encodings need different handling, and conflating them is the mistake this
module exists to avoid:

* **raster** — the diagram is an embedded image. Its labels are pixels, so OCR
  is the only way to read them. OCR returns a *bag of labels*: it never
  reports arrows, ordering, or grouping, so nothing here may be treated as
  evidence of topology.
* **vector** — the diagram is drawn with vector primitives (the norm for
  LaTeX/TikZ/PowerPoint ML papers). Its labels are real text that is *already*
  in ``page_texts``, so they are captured verbatim here with no OCR at all, and
  they stay text-verifiable.

The previous implementation only looked for raster image blocks, so the
architecture diagrams in papers like PETER (2105.11601) and ViT
(2010.11929) were invisible to the pipeline entirely.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import fitz

try:
    fitz.TOOLS.mupdf_display_warnings(False)
except (AttributeError, TypeError, OSError):  # pragma: no cover - cosmetic
    pass

from research_agent.config.settings import settings

_log = logging.getLogger(__name__)

# Caption forms seen in the wild: "Figure 1: ...", "Fig. 2. ...", "FIGURE 3 —",
# and the "Fig 4" spelling without a period. A caption is a caption only when it
# is short; a match running into body prose is a sentence that merely starts
# with the word, not a caption.
_CAPTION_RE = re.compile(r"^(?:Figure|Fig\.?|FIGURE)\s*(\d+)\s*[:.\)\u2014\u2013-]?\s*(.*)$", re.DOTALL)
_TABLE_CAPTION_RE = re.compile(r"^(?:Table|TABLE)\s*(\d+)\s*[:.\)]?\s*(.*)$", re.DOTALL)
_CAPTION_MAX_CHARS = 400

# Region sanity bounds (PDF points). Below these a "figure" is an inline glyph,
# a logo, a sub-panel, or a plot sparkline. Empirically the real architecture
# diagrams in the corpus are 150pt+ in both dimensions.
MIN_FIGURE_WIDTH_PT = 90
MIN_FIGURE_HEIGHT_PT = 60
MIN_FIGURE_AREA_PT2 = 8_000
# Diagrams never bleed into the running header or the page-number footer.
MIN_FIGURE_TOP_PT = 20
MIN_FIGURE_BOTTOM_PT = 25
# A region covering most of the page is a full-page raster artifact, not a
# figure a reader would cite.
MAX_FIGURE_PAGE_FRACTION = 0.85

# Vector artwork also needs enough primitives to be a diagram rather than a
# fraction bar or a table rule (a single horizontal line, for instance).
MIN_VECTOR_DRAWINGS = 8
# Panels of one figure sit a few points apart; distinct figures on the same
# page are much further apart, so this gap merges a figure's panels without
# merging the page.
VECTOR_CLUSTER_GAP_PT = 20
# Wrapped-label rejoining, in pixels at 300 dpi. A figure that writes a block
# name over two lines centres both lines on the same x; separate blocks are
# either far apart horizontally or separated by a box border. Measured on the
# Attention paper's Figure 1: the "Feed"/"Forward" pair is centred to within 0px
# and 15px apart at 24px line height (0.6), while the next block down begins
# 32px below the previous line (1.4) because a border sits in between.
WRAP_MAX_GAP_RATIO = 0.7
CENTER_TOLERANCE_PX = 8
CENTER_TOLERANCE_RATIO = 0.08
# A clipped vector region also catches body text that happens to sit beside the
# artwork. Diagram labels are short and unpunctuated; prose is neither. These
# bounds are deliberately conservative — they drop sentences, never labels.
MAX_LABEL_CHARS = 48
MAX_LABEL_WORDS = 6
# A vector region whose clipped text is mostly prose is a paragraph with a
# chart in it, not a diagram. Requiring half the lines to read as labels keeps
# the Attention paper's appendix heat-map pages ("The Law will never be
# defeated by the law of man") out of the figure store.
MIN_VECTOR_LABEL_DENSITY = 0.5
# Cap on the raw OCR text kept per figure. The measured architecture figure
# yields ~310 chars; a dense results plot can exceed 10k of axis tick labels,
# which is noise for architecture purposes and pure storage cost.
MAX_OCR_TEXT_CHARS = 4000


def _line_text(line: dict) -> str:
    return "".join(span["text"] for span in line.get("spans", [])).strip()


def _page_captions(page) -> list[dict]:
    """Captions on one page, each with its kind, number, text, and bbox.

    Matching is per *line*, not per block, because a caption block often runs
    into the paragraph beneath it — ViT's "Figure 1: Model overview. We split an
    image into fixed-size patches..." is one 600-character block. Testing whole
    blocks would reject that caption for being long; testing the first line
    catches it and keeps the sentence-boundary rule that rejects body prose
    which merely starts with the word "Figure".
    """
    out: list[dict] = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        block_top = block["bbox"][1]
        lines = block.get("lines", [])
        for index, line in enumerate(lines):
            text = _line_text(line)
            if not text or len(text) > _CAPTION_MAX_CHARS:
                continue
            match = _CAPTION_RE.match(text)
            kind = "figure"
            if not match:
                match = _TABLE_CAPTION_RE.match(text)
                kind = "table"
            if not match:
                continue
            line_bbox = line.get("bbox") or block["bbox"]
            # When the caption wraps, keep its full text (capped) so the stored
            # caption reads as the author wrote it — "Figure 3:" alone is not
            # a usable citation.
            full = text
            if len(text) < _CAPTION_MAX_CHARS:
                for following in lines[index + 1 :]:
                    tail = _line_text(following)
                    if not tail or len(full) + len(tail) + 1 > _CAPTION_MAX_CHARS:
                        break
                    # A following line starting a new reference or a new
                    # sentence-block ends the caption.
                    if _CAPTION_RE.match(tail) or _TABLE_CAPTION_RE.match(tail):
                        break
                    full = f"{full} {tail}"
            out.append(
                {
                    "kind": kind,
                    "number": int(match.group(1)),
                    "text": full,
                    "bbox": [round(float(v), 2) for v in line_bbox],
                    # Continuation lines of a wrapped caption carry the label
                    # text but are not themselves a caption heading.
                    "wrapped": index > 0,
                    "block_top": block_top,
                }
            )
    return out


def _nearest_figure_caption(captions: list[dict], region: fitz.Rect) -> dict | None:
    """The figure caption belonging to a diagram region, if there is one.

    Captions are typeset below their figure, so the nearest figure caption at
    or below the region's bottom edge is the match.

    The second candidate is a caption *above* the region, which is how LaTeX
    renders a float placed at the top of a page whose caption has already
    wrapped upward. Without it, tall multi-panel figures (ViT Figure 11, and
    the Attention Figure 5 on p.15) lost their caption entirely and were
    stored uncaptioned.
    """
    figures = [c for c in captions if c["kind"] == "figure" and not c.get("wrapped")]
    below = [c for c in figures if c["bbox"][1] >= region.y1 - 4]
    if below:
        return min(below, key=lambda c: c["bbox"][1])
    # Only accept an above-caption when it is close enough to plausibly belong
    # to this region, and when nothing below competes for it.
    above = [c for c in figures if c["bbox"][3] <= region.y0 + 4]
    if above and not figures:
        return max(above, key=lambda c: c["bbox"][3])
    return None


def _is_diagram_region(region: fitz.Rect, page) -> bool:
    """Reject decorations and full-bleed artifacts (logos, rules, watermarks)."""
    if region.width < MIN_FIGURE_WIDTH_PT or region.height < MIN_FIGURE_HEIGHT_PT:
        return False
    if region.get_area() < MIN_FIGURE_AREA_PT2:
        return False
    if region.y0 < MIN_FIGURE_TOP_PT or region.y1 > page.rect.height - MIN_FIGURE_BOTTOM_PT:
        return False
    return region.get_area() <= MAX_FIGURE_PAGE_FRACTION * page.rect.get_area()


def _cluster_rects(rects: list[fitz.Rect], gap: float) -> list[fitz.Rect]:
    """Merge overlapping/nearby rects into cluster boxes (union-find, O(n^2)).

    A page's drawing primitives must be clustered rather than unioned
    globally: on a page with two figures plus a table, one bounding box for
    everything would span the whole text column and swallow the body prose
    between them.
    """
    parent = list(range(len(rects)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    grown = [fitz.Rect(r.x0 - gap, r.y0 - gap, r.x1 + gap, r.y1 + gap) for r in rects]
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            if grown[i].intersects(grown[j]):
                union(i, j)

    boxes: dict[int, fitz.Rect] = {}
    for index, rect in enumerate(rects):
        root = find(index)
        current = boxes.get(root)
        boxes[root] = rect if current is None else current | rect
    return list(boxes.values())


def _vector_regions(page) -> list[fitz.Rect]:
    """Vector diagram regions on a page.

    Vector figures are emitted by MuPDF as ordinary text blocks, so a
    raster-only detector never sees them — which is why the architecture
    diagrams in papers like PETER and ViT were previously invisible. The text
    inside these regions is already part of ``page_texts``, so no OCR is needed.
    """
    try:
        drawings = page.get_drawings()
    except Exception:  # noqa: BLE001
        return []
    rects = [
        d["rect"]
        for d in drawings
        if d["rect"].width > 3 and d["rect"].height > 3 and d["rect"].get_area() > 0
    ]
    if len(rects) < MIN_VECTOR_DRAWINGS:
        return []
    # Panels of one figure sit a few points apart; separate figures on a page
    # are much further, so a small gap merges a figure without merging the page.
    clusters = _cluster_rects(rects, gap=VECTOR_CLUSTER_GAP_PT)
    out = []
    for cluster in clusters:
        if not _is_diagram_region(cluster, page):
            continue
        # Require the cluster to hold real artwork, not one stray rule.
        if sum(1 for r in rects if cluster.contains(fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))) < MIN_VECTOR_DRAWINGS:
            continue
        out.append(cluster)
    out.sort(key=lambda r: (r.y0, r.x0))
    return out


def ocr_region(page, region: fitz.Rect, dpi: int | None = None) -> tuple[str, str | None, str | None]:
    """OCR a single figure region.

    Returns ``(text, error, engine)``. Never raises: an unreadable diagram must
    not cost the paper its text. Rendering is clipped to the region so a
    full-page raster is never OCR'd.

    Block names that the figure wraps across two lines are rejoined here. The
    Attention paper's Figure 1 genuinely draws "Feed" and "Forward" on separate
    lines inside one box, so plain line-based OCR reports the component as
    "Forward" — a name the paper never uses, and one a reader could not find.
    """
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - environment dependent
        return "", f"ocr unavailable: {exc}", None
    try:
        pix = page.get_pixmap(dpi=dpi or settings.FIGURE_OCR_DPI, clip=region)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        lines = _ocr_label_lines(pytesseract, image)
        text = "\n".join(lines)
    except Exception as exc:  # noqa: BLE001
        return "", f"{type(exc).__name__}: {exc}", None
    try:
        engine = str(pytesseract.get_tesseract_version())
    except Exception:  # noqa: BLE001
        engine = "tesseract"
    return text, None, engine


def _ocr_label_lines(pytesseract, image) -> list[str]:
    """OCR an image into one entry per drawn label, rejoining wrapped lines.

    Tesseract already segments words into lines, so the only judgement needed
    is whether two consecutive lines are one label wrapped by the typesetter
    or two separate blocks. Both are told apart geometrically, by measurement
    on the acceptance figure rather than by a list of known words:

      * the two lines are horizontally centred on each other — wrapped text in
        a box shares a centre, while two blocks in different columns of a
        two-column diagram are hundreds of pixels apart;
      * and they are vertically tight, with no blank line between them. The
        measured "Feed"/"Forward" pair is 15px apart at 24px line height
        (0.6), while the next block down starts 32px below the previous line
        (1.4) because a box border sits in between.
    """
    try:
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    except Exception:  # noqa: BLE001
        # No word boxes: fall back to plain text rather than losing the figure.
        return _plain_text_lines(pytesseract, image)

    lines: list[list] = []
    index: dict[tuple, list] = {}
    keys = ("block_num", "par_num", "line_num")
    columns = [data.get(key, []) for key in keys]
    for i, raw in enumerate(data.get("text", [])):
        word = (raw or "").strip()
        if not word:
            continue
        try:
            confidence = float(data["conf"][i])
        except (TypeError, ValueError, IndexError):
            continue
        if confidence < 0:
            continue
        key = tuple(column[i] if i < len(column) else 0 for column in columns)
        box = (
            int(data["left"][i]),
            int(data["top"][i]),
            int(data["width"][i]),
            int(data["height"][i]),
        )
        if key in index:
            index[key][0].append(word)
            _grow_box(index[key][1], box)
        else:
            index[key] = [[word], list(box)]
            lines.append(index[key])
    if not lines:
        # Word data came back empty: keep the figure's text rather than
        # silently recording no labels for it.
        return _plain_text_lines(pytesseract, image)
    return _join_wrapped([(" ".join(words), tuple(box)) for words, box in lines])


def _plain_text_lines(pytesseract, image) -> list[str]:
    return [line for line in pytesseract.image_to_string(image).splitlines() if line.strip()]


def _grow_box(box: list, other: tuple) -> None:
    """Union a line's box with one word box, in place."""
    x, y, w, h = other
    x1 = max(box[0] + box[2], x + w)
    y1 = max(box[1] + box[3], y + h)
    box[0] = min(box[0], x)
    box[1] = min(box[1], y)
    box[2] = x1 - box[0]
    box[3] = y1 - box[1]


def _join_wrapped(lines: list[tuple[str, tuple]]) -> list[str]:
    """Collapse lines the typesetter wrapped into single labels, in one pass."""
    out: list[str] = []
    previous: tuple | None = None
    for text, box in lines:
        # Compare against the line immediately above, whether or not it merged
        # upward: a three-line label must be compared line-to-line throughout.
        wraps = previous is not None and _wraps_previous(box, previous)
        previous = box
        if wraps:
            out[-1] = f"{out[-1]} {text}"
            continue
        out.append(text)
    return out


def _wraps_previous(box: tuple, previous: tuple) -> bool:
    """True when ``box`` continues the label drawn on the ``previous`` line."""
    x, y, w, h = box
    px, py, pw, ph = previous
    if not h or not ph:
        return False
    # Wrapped lines are centred on each other, so this gap is near zero: the
    # measured pairs are 0.0px and 1.0px apart. A tolerance scaled to the line
    # width is what previously let a stray "a," 41px off-centre attach itself
    # to "Multi-Head Attention", so it stays deliberately tight.
    center_gap = abs((x + w / 2) - (px + pw / 2))
    if center_gap > max(CENTER_TOLERANCE_PX, CENTER_TOLERANCE_RATIO * max(w, pw)):
        return False
    return 0 <= (y - (py + ph)) <= WRAP_MAX_GAP_RATIO * ph


def _is_label_like(text: str) -> bool:
    """True when a text line reads as a diagram label rather than prose.

    A vector region is a bounding box, so a clip also catches the body text
    that happens to sit beside or inside the artwork. On the Attention paper's
    appendix pages the heat-map clusters swept up the sentence "The Law will
    never be defeated by the law of man" as if it were a component name.

    Diagram labels are short and unpunctuated; prose is neither. This is a
    conservative filter — it drops body text, and it never invents a label.
    """
    if len(text) > MAX_LABEL_CHARS:
        return False
    if text.endswith((".", ",", ";", ":")):
        return False
    # A run of ordinary words with a space-separated verb is a sentence.
    words = text.split()
    if len(words) > MAX_LABEL_WORDS:
        return False
    # A 4+ word line with internal spacing is a clause, not a block name.
    return not (len(words) >= 4 and " " in " ".join(words[1:]).strip())


def _in_region_labels(page, region: fitz.Rect, caption: str) -> tuple[str, int, int]:
    """Clip a figure region and split its text into labels vs. everything else.

    Returns ``(label_text, label_count, clipped_count)``. Labels are verbatim
    source strings, so a component read from here is verifiable against the same
    text the rest of the pipeline uses — which is why vector figures need no OCR.
    The counts let the caller judge whether the region is a diagram at all
    rather than a paragraph that happens to overlap a chart.
    """
    try:
        raw = page.get_text("text", clip=region)
    except Exception:  # noqa: BLE001
        return "", 0, 0
    caption_head = caption.split("\n")[0].strip()
    labels: list[str] = []
    seen: set[str] = set()
    clipped = 0
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # The caption is prose *about* the figure, not a block name in it.
        if stripped == caption_head or caption_head.startswith(stripped):
            continue
        clipped += 1
        if not _is_label_like(stripped) or stripped in seen:
            continue
        seen.add(stripped)
        labels.append(stripped)
    return "\n".join(labels), len(labels), clipped


def _label_density(label_count: int, clipped_count: int) -> float:
    """Share of a clipped region that reads as labels rather than prose.

    A vector region is a bounding box, so clipping it also catches the running
    text beside it. Requiring half the surviving lines to be label-like is what
    separates a real diagram from a paragraph with a chart in it — the
    Attention paper's appendix heat-map pages clip "The Law will never be
    defeated by the law of man" and are correctly rejected.
    """
    if not clipped_count:
        return 0.0
    return label_count / clipped_count


def _build_figure(
    *,
    page,
    page_num: int,
    region: fitz.Rect,
    captions: list[dict],
    source_kind: str,
    allow_ocr: bool,
) -> dict[str, Any] | None:
    caption = _nearest_figure_caption(captions, region)
    labels, label_count, clipped_count = _in_region_labels(
        page, region, caption["text"] if caption else ""
    )
    figure: dict[str, Any] = {
        "page": page_num + 1,
        "source_kind": source_kind,
        "bbox": [round(float(v), 2) for v in region],
        "caption": caption["text"] if caption else "",
        "figure_number": caption["number"] if caption else None,
        "figure_key": f"p{page_num + 1}:{source_kind}:{int(region.x0)}",
        "text_text": labels,
        "ocr_text": "",
        "ocr_status": "skipped",
        "ocr_error": None,
        "ocr_engine": None,
        "image_path": None,
        "label_density": round(_label_density(label_count, clipped_count), 3),
    }
    if figure["figure_number"] is not None:
        figure["figure_key"] = f"figure_{figure['figure_number']}"

    if source_kind == "vector" and _label_density(label_count, clipped_count) < MIN_VECTOR_LABEL_DENSITY:
        # Artwork whose clipped text is running prose, not a drawn diagram.
        # Storing it would let body text masquerade as component labels.
        return None

    if not allow_ocr or figure["text_text"].strip():
        # A vector figure's labels are already verbatim in the text layer, and
        # OCRing over them would only add noise.
        return figure
    if not settings.FIGURE_OCR_ENABLED:
        return figure
    text, error, engine = ocr_region(page, region)
    figure["ocr_text"] = text[:MAX_OCR_TEXT_CHARS]
    figure["ocr_engine"] = engine
    if error:
        figure["ocr_status"] = "failed"
        figure["ocr_error"] = error
        _log.info("figure OCR failed on p%d: %s", page_num + 1, error)
    else:
        figure["ocr_status"] = "ok"
    return figure


def detect_figures(doc, max_figures: int | None = None) -> list[dict[str, Any]]:
    """Detect a document's figure regions with captions, labels, and OCR.

    Best-effort by contract: a page or figure that cannot be measured is
    skipped, and the caller still receives the document's text intact.
    """
    limit = max_figures if max_figures is not None else settings.MAX_FIGURES_PER_PAPER
    figures: list[dict[str, Any]] = []
    for page_num in range(len(doc)):
        if limit and len(figures) >= limit:
            break
        try:
            page = doc[page_num]
            captions = _page_captions(page)
        except Exception as exc:  # noqa: BLE001
            _log.debug("caption scan failed on p%d: %s", page_num + 1, exc)
            continue

        seen: list[fitz.Rect] = []
        # Raster first: a hybrid figure is stored under the raster pass, which
        # is the only pass that can still add OCR text.
        for source_kind, regions, allow_ocr in (
            ("raster", _raster_regions(page), True),
            ("vector", _vector_regions(page), False),
        ):
            for region in regions:
                if limit and len(figures) >= limit:
                    break
                if any(region.intersects(r) for r in seen):
                    continue
                seen.append(region)
                figure = _build_figure(
                    page=page,
                    page_num=page_num,
                    region=region,
                    captions=captions,
                    source_kind=source_kind,
                    allow_ocr=allow_ocr,
                )
                if figure is not None:
                    figures.append(figure)
    return _dedupe_figures(figures)


def _dedupe_figures(figures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop repeat detections of the same figure, keeping the richest record.

    A multi-panel raster figure is several image blocks, so each panel can
    capture the same caption ("Figure 10: Position embeddings...") and claim
    the same figure number. Storing them as separate figures would give a
    component three identical, contradictory OCR sources. Panels are merged
    into one record; the caption is the first one seen.
    """
    merged: dict[tuple, dict[str, Any]] = {}
    order: list[tuple] = []
    for figure in figures:
        key = (figure["page"], figure.get("figure_number"))
        if key[1] is None:
            key = (figure["page"], figure["figure_key"])
        existing = merged.get(key)
        if existing is None:
            merged[key] = dict(figure)
            order.append(key)
            continue
        # Keep the union of the panel boxes and the longer label text.
        existing["bbox"] = [
            round(
                min(
                    fitz.Rect(existing["bbox"]).x0,
                    fitz.Rect(figure["bbox"]).x0,
                ),
                2,
            ),
            round(
                min(
                    fitz.Rect(existing["bbox"]).y0,
                    fitz.Rect(figure["bbox"]).y0,
                ),
                2,
            ),
            round(
                max(
                    fitz.Rect(existing["bbox"]).x1,
                    fitz.Rect(figure["bbox"]).x1,
                ),
                2,
            ),
            round(
                max(
                    fitz.Rect(existing["bbox"]).y1,
                    fitz.Rect(figure["bbox"]).y1,
                ),
                2,
            ),
        ]
        for field in ("text_text", "ocr_text"):
            if len(figure.get(field) or "") > len(existing.get(field) or ""):
                existing[field] = figure[field]
        if not existing.get("caption") and figure.get("caption"):
            existing["caption"] = figure["caption"]
        if existing.get("ocr_status") == "failed" and figure.get("ocr_status") == "ok":
            existing["ocr_status"] = "ok"
            existing["ocr_error"] = None
    return [merged[key] for key in order]


def _raster_regions(page) -> list[fitz.Rect]:
    try:
        blocks = page.get_text("dict")["blocks"]
    except Exception:  # noqa: BLE001
        return []
    out: list[fitz.Rect] = []
    for block in blocks:
        if block.get("type") != 1:
            continue
        try:
            region = fitz.Rect(block["bbox"])
        except (TypeError, ValueError):
            continue
        if _is_diagram_region(region, page):
            out.append(region)
    return out
