from __future__ import annotations

import json
import shutil
import subprocess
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
from research_agent.models.schemas import PaperMetadata

# Python urllib gets HTTP 406 from arXiv's edge on this network (TLS
# fingerprint), while curl succeeds consistently — same lesson as
# discovery/arxiv_client.py. Download PDFs with curl.
# Per-PDF download cap: fail fast so one slow host can't stall the pipeline.
CURL_TIMEOUT = 30


def _cache_path(paper_id: str) -> Path:
    safe_id = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in paper_id)
    return settings.PARSED_CACHE_DIR / f"{safe_id}.json"


def load_parsed_cache(paper_id: str) -> dict | None:
    """Return cached parsed text for a paper, or None on a miss/corrupt file.

    arXiv ToU-blessed: we cache the *extracted text* (the paper's own words),
    never the PDF binary, so repeated topics skip the curl download + MuPDF/
    OCR parse entirely.
    """
    path = _cache_path(paper_id)
    try:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and "text" in data else None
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
    tables: list[dict] = []
    figures: list[dict] = []
    captions: list[str] = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        page_texts.append(text)
        all_text += text + "\n"

        blocks = page.get_text("dict")["blocks"]
        for block in blocks:
            if block["type"] == 1:
                figures.append(
                    {
                        "page": page_num + 1,
                        "type": "image",
                        "bbox": block["bbox"],
                    }
                )
            elif block["type"] == 0:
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

        page_sections = _extract_sections(text, page_num + 1)
        sections.extend(page_sections)

    for text in page_texts:
        for stripped in text.split("\n"):
            stripped = stripped.strip()
            if stripped and (stripped.startswith(("Figure", "Fig.", "Table"))):
                captions.append(stripped)

    doc.close()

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
    sections: list[dict] = []
    current_section: str | None = None
    current_lines: list[str] = []

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.isupper() and 3 < len(stripped) < 80:
            if current_section:
                sections.append(
                    {
                        "title": current_section,
                        "content": " ".join(current_lines),
                        "page": page_num,
                    }
                )
            current_section = stripped
            current_lines = []
        else:
            current_lines.append(stripped)

    if current_section:
        sections.append(
            {
                "title": current_section,
                "content": " ".join(current_lines),
                "page": page_num,
            }
        )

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

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(dpi=300)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        text = pytesseract.image_to_string(img)
        all_text += text + "\n"

    doc.close()

    return {
        "text": all_text,
        "source_path": str(path),
        "method": "ocr",
    }


def process_paper(paper: PaperMetadata) -> dict:
    if not paper.pdf_url:
        raise ValueError(f"No PDF URL for paper {paper.paper_id}")

    cached = load_parsed_cache(paper.paper_id)
    if cached is not None:
        cached["cached"] = True
        return cached

    # Transient download: the PDF lives only inside this temp dir and is
    # deleted after extraction (arXiv ToU: no storing/serving PDFs).
    safe_id = "".join(c if c.isalnum() or c in "._-" else "_" for c in paper.paper_id)
    with TemporaryDirectory(prefix="rag_paper_") as tmp:
        pdf_path = download_pdf(paper.pdf_url, dest=Path(tmp) / f"{safe_id}.pdf")

        try:
            parsed = parse_pdf(pdf_path)
            quality = check_quality(parsed)

            if not quality["passed"]:
                try:
                    ocr_result = ocr_fallback(pdf_path)
                    parsed["text"] = ocr_result["text"]
                    parsed["ocr_used"] = True
                except Exception:  # noqa: BLE001
                    parsed["ocr_failed"] = True

            parsed["cached"] = False
            save_parsed_cache(paper.paper_id, parsed)
            return parsed
        except Exception:  # noqa: BLE001
            try:
                ocr_result = ocr_fallback(pdf_path)
                ocr_result["cached"] = False
                save_parsed_cache(paper.paper_id, ocr_result)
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
