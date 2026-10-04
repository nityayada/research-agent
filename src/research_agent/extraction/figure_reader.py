"""Read the labels drawn inside a figure, for figures no text layer can supply.

Extraction already stores two views of every figure: the PDF text layer
(``text_text``, exact for vector diagrams) and Tesseract output (``ocr_text``,
useful for plot axes). Neither sees a raster architecture whose block labels
exist only as pixels. In the measured corpus 33 of 70 figures carry under 200
characters of extractable text and 20 of those are raster regions, which is why
those papers still render as a skeleton of two or three nodes.

Rendering the stored ``page`` + ``bbox_json`` and asking a vision model to read
it is the only way to recover those labels. What it returns is stored as
``vision_text`` and then flows through the same deterministic verification as
OCR, so this stage adds evidence and never grants verification on its own: a
diagram reading can make a component *component-verified* but can never
establish an edge.

The stage is opt-in (``FIGURE_VISION_ENABLED``, off by default) and requires its
own model/key, because the configured text providers have no vision input.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from typing import Any

from research_agent.config.settings import settings

# Same ceiling figures.py applies to Tesseract output, so a runaway read cannot
# bloat a stored row.
MAX_VISION_TEXT_CHARS = 4000

_log = logging.getLogger(__name__)

# Ask for drawn labels only. Topology is deliberately not requested: an arrow in
# a picture is not a verifiable claim, and leaving it out of the response is the
# cheapest way to keep it out of the evidence store.
FIGURE_READ_PROMPT = (
    "Transcribe the text labels drawn inside this figure, in reading order.\n"
    "Rules:\n"
    "- Output only text that is visibly written in the image. Do not infer, "
    "expand, or explain anything.\n"
    "- Keep each label on its own entry, exactly as written (preserve maths "
    "symbols such as Q, K, V and subscripts).\n"
    "- Skip axis ticks, legends, and numeric values unless they are part of a "
    "block name.\n"
    "- If the image contains no readable text, return an empty list."
)

# A leading "1." / "-" / "*" / "•" marks one drawn label.
_LIST_ITEM = re.compile(r"^(?:\d+[.)]|[-*\u2022])\s*(?P<label>\S.*)$")

FIGURE_READ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Text labels visibly drawn in the figure.",
        },
        "is_architecture": {
            "type": "boolean",
            "description": (
                "True when the figure is a system/pipeline/architecture diagram, "
                "false for plots, tables and result charts."
            ),
        },
    },
    "required": ["labels", "is_architecture"],
    "additionalProperties": False,
}


def vision_configured() -> bool:
    """True when figure reading is switched on and has a model and key.

    Checked per call rather than cached so a setting change takes effect without
    a restart, and so a missing key degrades to "off" instead of raising.
    """
    if not settings.FIGURE_VISION_ENABLED:
        return False
    model = (settings.FIGURE_VISION_MODEL or "").strip()
    # Deliberately *not* falling back to LLM_API_KEY, even though some gateways
    # serve both: the vision base URL also has to be set, and quietly routing
    # figure crops through the text provider's credentials would send images to
    # a model that cannot read them.
    key = (settings.FIGURE_VISION_API_KEY or "").strip()
    return bool(model and key)


def needs_vision_read(text: str | None) -> bool:
    """True when a figure's stored text is too thin to attribute nodes from."""
    stored = text or ""
    return len(stored) < settings.FIGURE_VISION_MIN_TEXT_CHARS


def render_figure_crop(
    pdf_path: str | None,
    page: int | None,
    bbox: list[float] | None,
    *,
    dpi: int | None = None,
) -> bytes | None:
    """Render a figure's bounding box to PNG bytes.

    The coordinates were stored at extraction time, so this needs no re-detection
    and no figure image on disk (``image_path`` is never written). Returns None
    for anything unusable -- missing file, page or box, or a region that renders
    to nothing -- because a missing crop must skip one figure, never fail the
    paper.
    """
    if not pdf_path or not page or not bbox or len(bbox) != 4:
        return None
    try:
        import pymupdf
    except ImportError:  # pragma: no cover - fitz is a hard dependency
        _log.warning("pymupdf unavailable; cannot render figure crops")
        return None
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:  # noqa: BLE001
        _log.debug("figure crop skipped, cannot open %s: %s", pdf_path, exc)
        return None
    try:
        index = int(page) - 1
        if index < 0 or index >= doc.page_count:
            return None
        # Stored as [x0, y0, x1, y1] in PDF points; a non-positive extent would
        # render as an empty raster that the model reads as "no text".
        rect = pymupdf.Rect(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        if rect.is_empty or rect.width <= 1 or rect.height <= 1:
            return None
        pix = doc[index].get_pixmap(
            clip=rect, dpi=int(dpi or settings.FIGURE_VISION_DPI)
        )
        if pix.width < 8 or pix.height < 8:
            return None
        return pix.tobytes("png")
    except Exception as exc:  # noqa: BLE001
        _log.debug("figure crop render failed: %s", exc)
        return None
    finally:
        doc.close()


async def read_figure_labels(image: bytes) -> tuple[list[str], bool]:
    """Return the labels a vision model reads from one rendered figure.

    Returns ``([], False)`` on any failure: a provider error or a malformed
    response leaves the figure exactly as it was, which is the same state it
    would be in with the feature switched off.
    """
    if not image:
        return [], False
    try:
        from research_agent.llm.client import LLMClient

        client = LLMClient(
            model=settings.FIGURE_VISION_MODEL,
            base_url=settings.FIGURE_VISION_BASE_URL or None,
            api_key=settings.FIGURE_VISION_API_KEY or None,
        )
        encoded = base64.b64encode(image).decode("ascii")
        response = await client.client.chat.completions.create(
            model=client.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": FIGURE_READ_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{encoded}"},
                        },
                    ],
                }
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "figure_labels",
                    "schema": FIGURE_READ_SCHEMA,
                    "strict": True,
                },
            },
            max_tokens=1024,
            **({"extra_body": client._extra_body()} if client._extra_body() else {}),
        )
        content = response.choices[0].message.content or ""
    except Exception as exc:  # noqa: BLE001
        _log.warning("figure vision read failed: %s", exc)
        return [], False
    return parse_figure_read(content)


def _numbered_prose_labels(text: str) -> list[str]:
    """Recover labels from a numbered/bulleted list wrapped in prose.

    NVIDIA's vision endpoint accepts ``response_format=json_schema`` and answers
    HTTP 200 while ignoring it, returning prose instead:

        The text labels drawn inside the figure, in reading order, are:
        1. Query Encoder
        2. Key Encoder

    There is no ``[``/``]`` to salvage, so a strict parse discarded a read that
    actually succeeded. Reading the list items back recovers the labels, and
    because every entry is a visibly-written string the rest of the grounding
    pipeline still verifies it against the figure.
    """
    labels: list[str] = []
    for line in text.splitlines():
        item = _LIST_ITEM.match(line.strip())
        if item:
            value = item.group("label").strip().strip("\"'").rstrip(",;")
            if value:
                labels.append(value)
    return labels


def parse_figure_read(content: str) -> tuple[list[str], bool]:
    """Parse a vision response into (labels, is_architecture).

    Tolerates a fenced block, a bare list, and a numbered/bulleted list inside
    prose, because providers routinely wrap or replace the requested JSON and a
    strict parse here would silently discard a read that succeeded. Anything
    unrecognisable yields no labels rather than an exception.
    """
    if not content:
        return [], False
    text = content.strip()
    if text.startswith("```"):
        text = text.split("```")[1] if "```" in text[3:] else text[3:]
        text = text.removeprefix("json").strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end <= start:
            prose = _numbered_prose_labels(text)
            return (prose, False) if prose else ([], False)
        try:
            payload = {"labels": json.loads(text[start : end + 1])}
        except json.JSONDecodeError:
            prose = _numbered_prose_labels(text)
            return (prose, False) if prose else ([], False)
    if isinstance(payload, list):
        payload = {"labels": payload}
    if not isinstance(payload, dict):
        prose = _numbered_prose_labels(text)
        return (prose, False) if prose else ([], False)
    raw = payload.get("labels")
    labels = [str(x).strip() for x in raw if str(x).strip()] if isinstance(raw, list) else []
    return labels, bool(payload.get("is_architecture"))


def join_labels(labels: list[str]) -> str:
    """Render read labels the way stored figure text is stored: newline separated."""
    return "\n".join(labels)


def figure_stored_text(figure: dict[str, Any]) -> str:
    """Everything already known about a figure, from the two free sources.

    The text layer is verbatim for vector artwork and Tesseract covers plot
    axes, so vision is only worth a call where both came up nearly empty.
    """
    return "\n".join(
        str(figure.get(key) or "") for key in ("text_text", "ocr_text", "caption")
    )


async def enrich_figures_with_vision(
    parsed: dict[str, Any], pdf_path: str | None
) -> int:
    """Read labels for the figures whose stored text is too thin to use.

    Mutates ``parsed["figures"]`` in place, writing ``vision_text``,
    ``vision_status`` and ``vision_model``, and returns how many figures gained
    labels. Best-effort by contract: with the feature off, with no usable crop,
    or on any provider error, the figure keeps whatever the free sources found.

    Sequential on purpose. The extraction pool already runs one of these per
    paper concurrently, and firing a vision call per figure inside each would
    multiply into a burst the free tier answers with 429s.
    """
    if not vision_configured() or not pdf_path:
        return 0

    figures = parsed.get("figures")
    if not isinstance(figures, list):
        return 0

    read_count = 0
    for figure in figures:
        if read_count >= settings.FIGURE_VISION_MAX_FIGURES:
            break
        if not isinstance(figure, dict):
            continue
        figure.setdefault("vision_text", "")
        figure.setdefault("vision_status", "skipped")
        figure.setdefault("vision_model", None)
        if not needs_vision_read(figure_stored_text(figure)):
            figure["vision_status"] = "skipped"
            continue

        image = render_figure_crop(
            pdf_path, figure.get("page"), figure.get("bbox")
        )
        if not image:
            figure["vision_status"] = "no_crop"
            continue

        labels, _is_architecture = await read_figure_labels(image)
        if not labels:
            figure["vision_status"] = "empty"
            continue

        figure["vision_text"] = join_labels(labels)[:MAX_VISION_TEXT_CHARS]
        figure["vision_status"] = "ok"
        figure["vision_model"] = settings.FIGURE_VISION_MODEL
        read_count += 1

    if read_count:
        _log.info(
            "figure vision read %d thin figure(s) with %s",
            read_count,
            settings.FIGURE_VISION_MODEL,
        )
    return read_count