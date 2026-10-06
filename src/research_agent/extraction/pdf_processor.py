from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shutil
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import fitz

# PyMuPDF prints benign lower-level warnings (e.g. "cannot create appearance
# stream for Screen annotations") that are noise for text extraction. They do
# not affect extracted text, so keep the parser output clean.
try:
    fitz.TOOLS.mupdf_display_warnings(False)
except (AttributeError, TypeError, OSError):
    pass

from research_agent.config.settings import settings
from research_agent.extraction.figures import detect_figures
from research_agent.models.schemas import PaperMetadata
from research_agent.storage import db as store
from research_agent.utils import timing

_log = logging.getLogger(__name__)

# Python urllib gets HTTP 406 from arXiv's edge on this network (TLS
# fingerprint), while curl succeeds consistently — same lesson as
# discovery/arxiv_client.py. Download PDFs with curl.
# Per-PDF download cap: fail fast so one slow host can't stall the pipeline.
CURL_TIMEOUT = 30

# Parser generation marker. Bumped whenever section detection or the cached
# record shape changes; load_parsed_cache() rejects older generations so
# stale records (e.g. the all-caps "sections" like BLEU/<EOS>) are re-parsed
# instead of silently reused.
# "3" added detected figures (caption + text-layer labels + optional OCR) to the
# parsed record, so v2 records are re-parsed rather than reused without them.
# 4: figures may now carry vision_text read from the rendered crop by the
# figure vision stage. Stored extractions are version-stamped and an older stamp
# is treated as a miss, so bumping this is what lets an already-extracted paper
# pick up the new labels instead of serving its cached figures forever.
EXTRACTOR_VERSION = "4"

# --- Section detection ----------------------------------------------------
# The old rule (any standalone ALL-CAPS line <80 chars is a heading) matched
# table fragments — for 1706.03762 it produced 24 "sections" like O(1), BLEU,
# EN-DE, <EOS> and zero real ones. Real headings are found with two signals:
#   1. font: dict-mode span sizes (headings are larger than body, or bold), and
#   2. numbering: "3 Model Architecture", or number and title on separate
#      lines ("3\nModel Architecture" — how MuPDF emits centered headings).
# A candidate must ALSO pass the textual gate below, so body-size table
# legends like "GNMT + RL [38]" or "WSJ 23 F1" can never become sections.
_NUMBER_ONLY_RE = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s*$")
_NUMBERED_TITLE_RE = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+(.+?)\s*$")

# Full vocabulary of academic heading phrases (documentation value; matching
# is case-insensitive). Single-word acceptance is gated by the strong/weak
# sets below — see _known_heading().
_KNOWN_HEADINGS = frozenset(
    {
        "abstract",
        "introduction",
        "background",
        "related work",
        "related works",
        "prior work",
        "preliminaries",
        "problem formulation",
        "method",
        "methods",
        "methodology",
        "approach",
        "model",
        "model architecture",
        "model details",
        "architecture",
        "network architecture",
        "training",
        "training details",
        "experiments",
        "experimental setup",
        "experimental results",
        "results",
        "results and discussion",
        "discussion",
        "evaluation",
        "ablation",
        "ablation study",
        "ablations",
        "analysis",
        "conclusion",
        "conclusions",
        "conclusion and future work",
        "summary",
        "future work",
        "limitations",
        "implementation details",
        "datasets",
        "setup",
        "references",
        "bibliography",
        "acknowledgment",
        "acknowledgments",
        "acknowledgement",
        "acknowledgements",
        "appendix",
    }
)
# Single-word lines only count as *unnumbered* headings when they are in
# this set. Words like "model" or "training" are real sections when numbered
# ("5 Training") but are also table row/column labels, so accepting them bare
# misattributes table text as sections (observed on 1706.03762: a bare
# "Model" and a second bare "Training" from Table 2).
_STRONG_SINGLE_WORDS = frozenset(
    {
        "abstract",
        "introduction",
        "background",
        "conclusion",
        "conclusions",
        "references",
        "bibliography",
        "acknowledgment",
        "acknowledgments",
        "acknowledgement",
        "acknowledgements",
        "appendix",
    }
)
# Risky single words: accepted as headings only when numbered. Multi-word
# titles pass the word-count rule on their own.
_WEAK_SINGLE_WORDS = frozenset(
    {
        "method",
        "methods",
        "methodology",
        "approach",
        "model",
        "architecture",
        "training",
        "experiments",
        "results",
        "discussion",
        "evaluation",
        "analysis",
        "setup",
        "summary",
        "datasets",
        "limitations",
    }
)
# Prefixes that mark a heading family ("Appendix A", "Appendix B.1", ...).
_KNOWN_HEADING_PREFIXES = ("appendix",)
# Two-line "12\nConclusion" candidates with a larger section number are
# almost always table values (BLEU scores like 23.75, 39.2); real papers
# rarely number past the mid-teens.
_TWO_LINE_MAX_SECTION = 15
# A title carrying a citation marker ("Deep-Att + PosUnk [39]") is a table
# row or caption, never a heading.
_CITATION_MARK_RE = re.compile(r"\[\d+\]")


def _norm_heading(title: str) -> str:
    return title.strip().rstrip(".").strip()


def _known_heading(title: str, *, weak_ok: bool = False) -> bool:
    """Set-membership check for heading phrases.

    Multi-word phrases and strong singles always count; weak singles
    ("model", "training", ...) only when numbered (weak_ok=True), since bare
    they are usually table labels.
    """
    folded = _norm_heading(title).casefold()
    if folded.startswith(_KNOWN_HEADING_PREFIXES):
        return True
    if folded not in _KNOWN_HEADINGS:
        return False
    if " " in folded or folded in _STRONG_SINGLE_WORDS:
        return True
    return weak_ok and folded in _WEAK_SINGLE_WORDS


def _looks_like_title(text: str) -> bool:
    """Textual gate shared by every heading path: 2-90 chars and either at
    least two words or a strong single-word heading. Single ALL-CAPS tokens
    like BLEU, O(1), 100K or <EOS> fail here unconditionally."""
    title = _norm_heading(text)
    if not 2 <= len(title) <= 90:
        return False
    return len(title.split()) >= 2 or _known_heading(title)


def _number_level(number: str) -> int:
    return number.count(".") + 1


def _sane_number(number: str, *, two_line: bool = False) -> bool:
    """Reject years/page numbers masquerading as section numbers ("2023").
    The two-line form ("23.75\\nDeep-Att...") additionally rejects table
    measurements: real sections rarely number past the mid-teens."""
    try:
        first = int(number.split(".")[0])
    except ValueError:
        return False
    if two_line and first > _TWO_LINE_MAX_SECTION:
        return False
    return first <= 50


def _two_line_title_ok(title: str) -> bool:
    """Title gate for the number-on-its-own-line form: a real title, a weak
    single word ("5 Training"), and never a citation-carrying table row."""
    if _CITATION_MARK_RE.search(title):
        return False
    return _looks_like_title(title) or _known_heading(title, weak_ok=True)


def _page_rich_lines(page) -> list[dict]:
    """Text lines with font signals (size, bold, vertical position) from
    MuPDF dict mode. Used only for heading detection — the flat text still
    comes from get_text("text") so extraction output is byte-stable."""
    lines: list[dict] = []
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except Exception:  # noqa: BLE001
        return lines
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            words: list[str] = []
            size = 0.0
            bold = False
            for span in line.get("spans", []) or []:
                words.extend(str(span.get("text", "")).split())
                try:
                    size = max(size, float(span.get("size", 0.0)))
                except (TypeError, ValueError):
                    pass
                try:
                    if int(span.get("flags", 0)) & 16:
                        bold = True
                except (TypeError, ValueError):
                    pass
            text = " ".join(words)
            if not text:
                continue
            bbox = line.get("bbox") or (0, 0, 0, 0)
            lines.append({"text": text, "size": size, "bold": bold, "y": float(bbox[1])})
    return lines


def _body_font_size(all_lines: list[dict]) -> float:
    """Modal font size of long lines (almost surely body text)."""
    long_sizes = [round(line["size"] * 2) / 2 for line in all_lines if len(line["text"]) >= 30]
    pool = long_sizes or [round(line["size"] * 2) / 2 for line in all_lines]
    if not pool:
        return 10.0
    return Counter(pool).most_common(1)[0][0]


def _detect_headings(rich_pages: list[list[dict]], body_size: float) -> list[dict]:
    """Find real section headings in document order.

    A candidate must pass _looks_like_title AND one of: a sane section
    number, a known heading name, or a strictly-larger font. Returns
    {title, number|None, level, page, two_line}.
    """
    headings: list[dict] = []
    for page_num, lines in enumerate(rich_pages, start=1):
        ordered = sorted(lines, key=lambda line: line["y"])
        i = 0
        while i < len(ordered):
            line = ordered[i]
            text = line["text"]
            size = line["size"]
            bold = line["bold"]
            consumed = 1
            candidate: tuple | None = None
            only = _NUMBER_ONLY_RE.match(text)
            if only and _sane_number(only.group(1), two_line=True) and i + 1 < len(ordered):
                nxt = ordered[i + 1]
                if _two_line_title_ok(nxt["text"]):
                    next_title = _norm_heading(nxt["text"])
                    if (
                        _known_heading(next_title, weak_ok=True)
                        or max(size, nxt["size"]) > body_size + 0.75
                        or ((bold or nxt["bold"]) and len(next_title.split()) >= 2)
                    ):
                        candidate = (only.group(1), next_title, True)
                        consumed = 2
            if candidate is None:
                titled = _NUMBERED_TITLE_RE.match(text)
                title = _norm_heading(titled.group(2)) if titled else ""
                title_ok = bool(titled) and (
                    _looks_like_title(title) or _known_heading(title, weak_ok=True)
                )
                font_ok = (
                    (_known_heading(title, weak_ok=True) and size >= body_size - 0.25)
                    or size > body_size + 0.75
                    or (bold and len(title.split()) >= 2)
                )
                if titled and _sane_number(titled.group(1)) and title_ok and font_ok:
                    candidate = (titled.group(1), title, False)
            if candidate is None and _looks_like_title(text):
                title = _norm_heading(text)
                if size > body_size + 0.75 or (
                    _known_heading(title) and (bold or size >= body_size - 0.25)
                ):
                    candidate = (None, title, False)
            if candidate is not None:
                number, title, two_line = candidate
                headings.append(
                    {
                        "title": title,
                        "number": number,
                        "level": _number_level(number) if number else 1,
                        "page": page_num,
                        "two_line": two_line,
                    }
                )
            i += consumed
    return headings


def _heading_anchors(heading: dict) -> list[tuple[str, int]]:
    """(needle, title-offset) variants locating a heading in flat text, most
    specific first. The bare-title variant is last because short titles also
    occur mid-sentence (without the surrounding newlines)."""
    title = heading["title"]
    number = heading.get("number")
    anchors: list[tuple[str, int]] = []
    if number:
        if heading.get("two_line"):
            anchors.append((f"{number}\n{title}\n", len(number) + 1))
            anchors.append((f"{number}.\n{title}\n", len(number) + 2))
        else:
            anchors.append((f"{number} {title}", len(number) + 1))
            anchors.append((f"{number}. {title}", len(number) + 2))
    anchors.append(("\n" + title + "\n", 1))
    return anchors


def _locate_sections(headings: list[dict], full_text: str) -> list[dict]:
    """Attach char offsets and content slices to detected headings.

    Sections whose title cannot be located keep char offsets None (still
    usable as structural markers); content of located sections spans from the
    end of their title to the start of the next located heading.
    """
    located: list[dict] = []
    cursor = 0
    for heading in headings:
        entry = {
            "title": heading["title"],
            "number": heading.get("number"),
            "level": heading.get("level", 1),
            "content": "",
            "page": heading["page"],
            "char_start": None,
            "char_end": None,
        }
        for needle, offset in _heading_anchors(heading):
            idx = full_text.find(needle, cursor)
            if idx != -1:
                entry["char_start"] = idx + offset
                entry["char_end"] = idx + offset + len(heading["title"])
                cursor = entry["char_end"]
                break
        if entry["char_start"] is None and full_text.startswith(heading["title"] + "\n"):
            # Heading is the very first line: no leading newline to anchor on.
            entry["char_start"] = 0
            entry["char_end"] = len(heading["title"])
            cursor = entry["char_end"]
        located.append(entry)
    positioned = [entry for entry in located if entry["char_start"] is not None]
    for pos, entry in enumerate(positioned):
        end = positioned[pos + 1]["char_start"] if pos + 1 < len(positioned) else len(full_text)
        entry["content"] = full_text[entry["char_end"] : end].strip()
    return located


def _cache_path(paper_id: str) -> Path:
    safe_id = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in paper_id)
    return settings.PARSED_CACHE_DIR / f"{safe_id}.json"


def _sha256_file(path: Path) -> str | None:
    """Content hash of the downloaded PDF ("if available" per the extraction
    contract). None when the file is already gone — never fatal."""
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def load_parsed_cache(paper_id: str) -> dict | None:
    """Return cached parsed text for a paper, or None on a miss/corrupt file.

    Records stamped with an older EXTRACTOR_VERSION are treated as a miss so
    stale parses (e.g. the all-caps "sections") are re-parsed with the fixed
    detector instead of silently reused. Dead temp-dir source_path values from
    older records are stripped on load.
    """
    path = _cache_path(paper_id)
    try:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "text" not in data:
            return None
        if data.get("extractor_version") != EXTRACTOR_VERSION:
            return None
        data.pop("source_path", None)
        return data
    except (OSError, ValueError):
        return None


def save_parsed_cache(paper_id: str, parsed: dict) -> None:
    try:
        path = _cache_path(paper_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(parsed), encoding="utf-8")
    except (OSError, ValueError, TypeError):
        # A failed cache write is never fatal to the pipeline.
        pass


def _find_curl() -> str | None:
    seen: set[str] = set()
    candidates = ["/usr/bin/curl", "/opt/homebrew/bin/curl", shutil.which("curl") or ""]
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        try:
            proc = subprocess.run(
                [candidate, "--version"], capture_output=True, timeout=10, check=False
            )
            if proc.returncode == 0:
                return candidate
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def download_pdf(pdf_url: str, dest: Path) -> Path:
    """Fetch a PDF to an explicit destination (caller owns the lifecycle).

    Per the arXiv ToU we never persistently store or serve PDFs: production
    callers pass a temp-dir path so the file is deleted after text extraction.
    Users read full papers via the official arxiv.org links in the UI.
    """
    url = pdf_url if pdf_url.startswith("http") else f"https://arxiv.org{pdf_url}"

    dest.parent.mkdir(parents=True, exist_ok=True)

    curl = _find_curl()
    if curl is None:
        raise RuntimeError("curl is required for PDF download but was not found on PATH")

    try:
        proc = subprocess.run(
            [
                curl,
                "-sSL",
                "-A",
                settings.arxiv_user_agent,
                "--max-time",
                str(CURL_TIMEOUT),
                "-o",
                str(dest),
                url,
            ],
            capture_output=True,
            text=True,
            timeout=CURL_TIMEOUT + 10,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Failed to download PDF from {pdf_url}: timed out") from exc

    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        detail = proc.stderr.strip()[:200] if proc.stderr else f"exit {proc.returncode}"
        raise RuntimeError(f"Failed to download PDF from {pdf_url}: {detail}")

    return dest


def parse_pdf(pdf_path: Path | str) -> dict:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    doc = fitz.open(str(path))

    metadata = {
        "title": doc.metadata.get("title", ""),
        "author": doc.metadata.get("author", ""),
        "subject": doc.metadata.get("subject", ""),
        "pages": len(doc),
        "created": doc.metadata.get("creationDate", ""),
        "modified": doc.metadata.get("modDate", ""),
    }

    sections: list[dict] = []
    all_text = ""
    page_texts: list[str] = []
    rich_pages: list[list[dict]] = []
    tables: list[dict] = []
    captions: list[str] = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        page_texts.append(text)
        all_text += text + "\n"
        rich_pages.append(_page_rich_lines(page))

        blocks = page.get_text("dict")["blocks"]
        for block in blocks:
            if block["type"] == 0:
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text_span = span["text"].strip()
                        if text_span and "Table" in text_span:
                            tables.append(
                                {
                                    "page": page_num + 1,
                                    "text": text_span,
                                }
                            )

    for text in page_texts:
        for stripped in text.split("\n"):
            stripped = stripped.strip()
            if stripped and stripped.startswith(("Figure", "Fig.", "Table")):
                captions.append(stripped)

    # Figures are best-effort and isolated: a document whose artwork cannot be
    # measured still returns its full text, sections, and tables.
    try:
        figures = detect_figures(doc)
    except Exception as exc:  # noqa: BLE001
        _log.warning("figure detection failed for %s: %s", path.name, exc)
        figures = []

    doc.close()

    body_size = _body_font_size([line for page_lines in rich_pages for line in page_lines])
    sections = _locate_sections(_detect_headings(rich_pages, body_size), all_text)

    return {
        "metadata": metadata,
        "text": all_text,
        "page_texts": page_texts,
        "sections": sections,
        "tables": tables,
        "figures": figures,
        "captions": captions,
        "page_count": len(page_texts),
        "source_path": str(path),
    }


def _extract_sections(text: str, page_num: int) -> list[dict]:
    """Text-only section detection (no font info available).

    Conservative by design: without font evidence only numbered headings and
    known academic headings count — a standalone ALL-CAPS token like BLEU or
    <EOS> is never a section. Used for OCR text and as the public entry point;
    MuPDF parses go through the font-aware _detect_headings() instead.
    Char offsets are tracked exactly (line starts + leading whitespace), so
    chunk attribution works for OCR records too.
    """
    lines = text.split("\n")
    starts: list[int] = []
    pos = 0
    for raw in lines:
        starts.append(pos)
        pos += len(raw) + 1

    def span(line_idx: int) -> tuple[int, int]:
        raw = lines[line_idx]
        stripped = raw.strip()
        start = starts[line_idx] + (len(raw) - len(raw.lstrip()))
        return start, start + len(stripped)

    sections: list[dict] = []
    current: dict | None = None
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        heading: tuple | None = None
        only = _NUMBER_ONLY_RE.match(line)
        if only and _sane_number(only.group(1), two_line=True) and i + 1 < len(lines):
            nxt = _norm_heading(lines[i + 1].strip())
            if _two_line_title_ok(nxt):
                num_start, _ = span(i)
                _, title_end = span(i + 1)
                heading = (only.group(1), nxt, num_start, title_end)
                i += 1
        if heading is None:
            titled = _NUMBERED_TITLE_RE.match(line)
            if titled and _sane_number(titled.group(1)):
                title = _norm_heading(titled.group(2))
                if _known_heading(title, weak_ok=True):
                    title_start, title_end = span(i)
                    heading = (titled.group(1), title, title_start, title_end)
            elif line and _known_heading(line) and len(line.split()) <= 6:
                title = _norm_heading(line)
                title_start, title_end = span(i)
                heading = (None, title, title_start, title_end)
        if heading is not None:
            if current is not None:
                sections.append(current)
            number, title, char_start, char_end = heading
            current = {
                "title": title,
                "number": number,
                "level": _number_level(number) if number else 1,
                "content": "",
                "page": page_num,
                "char_start": char_start,
                "char_end": char_end,
            }
        i += 1
    if current is not None:
        sections.append(current)
    for pos_idx, entry in enumerate(sections):
        end = sections[pos_idx + 1]["char_start"] if pos_idx + 1 < len(sections) else len(text)
        entry["content"] = text[entry["char_end"] : end].strip()
    return sections


def check_quality(parsed: dict) -> dict:
    text = parsed["text"]
    page_count = parsed["page_count"]
    sections = parsed["sections"]

    text_length = len(text)
    section_count = len(sections)

    quality = {
        "text_length": text_length,
        "section_count": section_count,
        "page_count": page_count,
        "sufficient_text": text_length > 500,
        "sufficient_sections": section_count >= 2,
        "passed": text_length > 500 and section_count >= 2,
    }

    return quality


def ocr_fallback(pdf_path: Path | str) -> dict:
    import pytesseract
    from PIL import Image

    path = Path(pdf_path)
    doc = fitz.open(str(path))
    all_text = ""
    page_texts: list[str] = []
    sections: list[dict] = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(dpi=300)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        text = pytesseract.image_to_string(img)
        page_texts.append(text)
        all_text += text + "\n"
        # OCR has no font info, but numbered headings usually survive — salvage
        # structure with the conservative text-only detector.
        sections.extend(_extract_sections(text, page_num + 1))

    page_count = len(doc)
    doc.close()

    return {
        "text": all_text,
        "page_texts": page_texts,
        "sections": sections,
        "page_count": page_count,
        "source_path": str(path),
        "method": "ocr",
    }


def _stamp_provenance(parsed: dict, pdf_path: Path) -> None:
    """Attach reuse metadata: content hash, timestamp, parser generation.

    The temp PDF is deleted right after this, so these fields — not the file —
    are what let later runs and LLM retries reuse the extraction.
    """
    parsed["pdf_sha256"] = _sha256_file(pdf_path)
    parsed["extracted_at"] = datetime.now(UTC).isoformat()
    parsed["extractor_version"] = EXTRACTOR_VERSION
    # The temp file no longer exists once the TemporaryDirectory closes; never
    # persist a dead path (a retry must use the stored text, not reopen this).
    parsed.pop("source_path", None)


def _load_stored_extraction(paper_id: str) -> dict | None:
    """Read-through from SQLite (never fatal: any store error is a miss)."""
    try:
        with store.session_scope() as session:
            record = store.load_extraction(session, paper_id, EXTRACTOR_VERSION)
            # Detach plain data before the session closes.
            return json.loads(json.dumps(record)) if record is not None else None
    except Exception:  # noqa: BLE001
        return None


def _save_stored_extraction(paper: PaperMetadata, parsed: dict) -> None:
    """Mirror a fresh extraction into SQLite (never fatal to the pipeline)."""
    try:
        from research_agent.extraction.chunker import chunk_document

        with store.session_scope() as session:
            store.save_extraction(
                session,
                paper.paper_id,
                paper.title,
                parsed,
                chunk_document(parsed, paper.paper_id),
                EXTRACTOR_VERSION,
            )
    except Exception as exc:  # noqa: BLE001
        _log.debug("SQLite extraction mirror skipped for %s: %s", paper.paper_id, exc)


def _read_figure_vision(parsed: dict, pdf_path: Path) -> int:
    """Fill in labels for figures whose text layer and OCR came up empty.

    Never raises: a figure read that fails leaves the figure exactly as the two
    free sources left it, which is the state it would be in with the feature
    switched off. Losing a diagram's labels must not cost the paper its text.
    """
    from research_agent.extraction.figure_reader import (
        enrich_figures_with_vision,
        vision_configured,
    )

    if not vision_configured():
        return 0
    try:
        return asyncio.run(enrich_figures_with_vision(parsed, str(pdf_path)))
    except Exception as exc:  # noqa: BLE001
        _log.info("figure vision pass skipped for %s: %s", pdf_path.name, exc)
        return 0


def process_paper(paper: PaperMetadata) -> dict:
    if not paper.pdf_url:
        raise ValueError(f"No PDF URL for paper {paper.paper_id}")

    cached = load_parsed_cache(paper.paper_id)
    if cached is not None:
        cached["cached"] = True
        # Mirror into SQLite when that copy is missing or parser-stale: the
        # durable store is the source of truth for stored text (and everything
        # that verifies against it, e.g. the evidence harness). Without this a
        # paper served from the on-disk cache keeps an empty papers.full_text.
        if _load_stored_extraction(paper.paper_id) is None:
            _save_stored_extraction(paper, cached)
        return cached

    # Durable store second: a previous run's extraction (or an imported
    # legacy JSON record) avoids the download entirely.
    stored = _load_stored_extraction(paper.paper_id)
    if stored is not None:
        stored["cached"] = True
        return stored

    # Transient download: the PDF lives only inside this temp dir and is
    # deleted after extraction (arXiv ToU: no storing/serving PDFs).
    safe_id = "".join(c if c.isalnum() or c in "._-" else "_" for c in paper.paper_id)
    with TemporaryDirectory(prefix="rag_paper_") as tmp:
        with timing.stage("pdf_download"):
            pdf_path = download_pdf(paper.pdf_url, dest=Path(tmp) / f"{safe_id}.pdf")

        try:
            with timing.stage("pdf_parse"):
                parsed = parse_pdf(pdf_path)
            quality = check_quality(parsed)

            if not quality["passed"]:
                try:
                    with timing.stage("ocr"):
                        ocr_result = ocr_fallback(pdf_path)
                    parsed["text"] = ocr_result["text"]
                    parsed["page_texts"] = ocr_result["page_texts"]
                    parsed["sections"] = ocr_result["sections"]
                    parsed["page_count"] = ocr_result["page_count"]
                    parsed["ocr_used"] = True
                except Exception:  # noqa: BLE001
                    parsed["ocr_failed"] = True

            _stamp_provenance(parsed, pdf_path)
            # Figure vision runs here, inside the temp-dir scope, because the
            # crops are rendered from the PDF and arXiv's terms do not allow
            # keeping it. process_paper is sync and reached via
            # asyncio.to_thread, so this thread has no running loop and
            # asyncio.run owns the event loop for the duration safely.
            with timing.stage("vision"):
                _read_figure_vision(parsed, pdf_path)
            parsed["cached"] = False
            save_parsed_cache(paper.paper_id, parsed)
            _save_stored_extraction(paper, parsed)
            return parsed
        except Exception:  # noqa: BLE001
            try:
                with timing.stage("ocr"):
                    ocr_result = ocr_fallback(pdf_path)
                _stamp_provenance(ocr_result, pdf_path)
                ocr_result["cached"] = False
                save_parsed_cache(paper.paper_id, ocr_result)
                _save_stored_extraction(paper, ocr_result)
                return ocr_result
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"Failed to process paper {paper.paper_id}: {exc}")


def extract_paper_document(parsed: dict) -> dict:
    return {
        "paper_id": parsed.get("metadata", {}).get("title", ""),
        "title": parsed.get("metadata", {}).get("title", ""),
        "metadata": parsed.get("metadata", {}),
        "text": parsed.get("text", ""),
        "page_texts": parsed.get("page_texts", []),
        "sections": parsed.get("sections", []),
        "tables": parsed.get("tables", []),
        "figures": parsed.get("figures", []),
        "captions": parsed.get("captions", []),
        "page_count": parsed.get("page_count", 0),
        "ocr_used": parsed.get("ocr_used", False),
    }


def ocr_document_figures(doc) -> list[dict]:
    """Detect a document's figures. Exposed for tests and callers holding a
    fitz document; ``parse_pdf`` is the normal entry point."""
    return detect_figures(doc)
