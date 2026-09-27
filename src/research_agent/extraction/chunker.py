"""Section-aware chunking of parsed papers.

Splits extracted full text into ordered, page-attributed chunks tagged with
their section heading. Chunks are the reusable unit for LLM analysis: each
one carries a stable chunk_id (paper_id + page + order) so the model can cite
{chunk_id, page, section} as evidence and a later retry can re-analyze the
stored chunks without touching the PDF again.
"""

from __future__ import annotations

import logging
import re

_log = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\S+")


def chunk_document(
    parsed: dict,
    paper_id: str,
    target_chars: int = 1200,
    overlap_chars: int = 200,
) -> list[dict]:
    """Split a parsed record into ordered chunk dicts.

    Windows never cross a page boundary; each chunk records its page, the
    nearest preceding section heading ("preamble" when none), and doc-level
    char offsets into parsed["text"]. Never raises — a chunking failure must
    not fail parsing (callers fall back to whole-text analysis).
    """
    try:
        return _chunk_document(parsed, paper_id, target_chars, overlap_chars)
    except Exception as exc:  # noqa: BLE001
        _log.warning("chunk_document failed for %s: %s", paper_id, exc)
        return []


def _chunk_document(
    parsed: dict, paper_id: str, target_chars: int, overlap_chars: int
) -> list[dict]:
    full_text = parsed.get("text", "") or ""
    page_texts = parsed.get("page_texts") or ([full_text] if full_text else [])
    sections = parsed.get("sections", []) or []

    # Doc-level offsets of each page (matches parse_pdf's text + "\n" join).
    page_starts: list[int] = []
    pos = 0
    for page_text in page_texts:
        page_starts.append(pos)
        pos += len(page_text) + 1

    # (offset, title) markers for section attribution, document order.
    markers = sorted(
        (s["char_start"], s.get("title") or "untitled")
        for s in sections
        if isinstance(s, dict) and s.get("char_start") is not None
    )

    chunks: list[dict] = []
    order = 0
    for page_num, page_text in enumerate(page_texts, start=1):
        if not page_text.strip():
            continue
        page_start = page_starts[page_num - 1]
        spans = list(_WORD_RE.finditer(page_text))
        if not spans:
            continue
        idx = 0
        while idx < len(spans):
            end = idx + 1
            while end < len(spans) and spans[end].end() - spans[idx].start() < target_chars:
                end += 1
            win_start = spans[idx].start()
            win_end = spans[end - 1].end()
            text = page_text[win_start:win_end]
            doc_start = page_start + win_start
            section = "preamble"
            for offset, title in markers:
                if offset <= doc_start:
                    section = title
                else:
                    break
            chunks.append(
                {
                    "chunk_id": f"{paper_id}:p{page_num}:{order}",
                    "paper_id": paper_id,
                    "text": text,
                    "page": page_num,
                    "section": section,
                    "order": order,
                    "char_start": doc_start,
                    "char_end": page_start + win_end,
                }
            )
            order += 1
            if end >= len(spans):
                break
            # Overlap: back up so the next window re-covers ~overlap_chars.
            back = end - 1
            while back > idx and spans[end - 1].end() - spans[back].start() < overlap_chars:
                back -= 1
            idx = max(idx + 1, back)
    return chunks
