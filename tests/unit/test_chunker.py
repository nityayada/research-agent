"""Unit tests for section-aware chunking."""

from research_agent.extraction.chunker import chunk_document, join_line_break_hyphens


def _parsed(pages: list[str], sections: list[dict] | None = None) -> dict:
    text = ""
    for page in pages:
        text += page + "\n"
    return {"text": text, "page_texts": pages, "sections": sections or []}


def test_chunks_never_cross_pages_and_offsets_round_trip():
    page1 = " ".join(f"w{i}" for i in range(400))
    page2 = " ".join(f"v{i}" for i in range(400))
    chunks = chunk_document(_parsed([page1, page2]), "p1", target_chars=500, overlap_chars=100)
    assert len(chunks) >= 4
    pages = {c["page"] for c in chunks}
    assert pages == {1, 2}
    for chunk in chunks:
        assert 0 < len(chunk["text"]) <= 750  # target + one long word of slack
        assert chunk["chunk_id"].startswith("p1:p")
        # Offsets slice back to exactly the chunk text.
        assert (
            _parsed([page1, page2])["text"][chunk["char_start"] : chunk["char_end"]]
            == (chunk["text"])
        )


def test_chunks_carry_section_attribution():
    page = "Abstract text here. " * 30 + "\nIntroduction\n" + "Body words here. " * 60
    intro_at = page.index("Introduction\n")
    full = page + "\n"
    sections = [
        {
            "title": "Abstract",
            "page": 1,
            "char_start": 0,
            "char_end": len("Abstract"),
        },
        {
            "title": "Introduction",
            "page": 1,
            "char_start": intro_at,
            "char_end": intro_at + len("Introduction"),
        },
    ]
    assert full[intro_at : intro_at + len("Introduction")] == "Introduction"
    chunks = chunk_document(
        {"text": full, "page_texts": [page], "sections": sections},
        "p2",
        target_chars=300,
        overlap_chars=60,
    )
    assert chunks[0]["section"] == "Abstract"
    assert chunks[-1]["section"] == "Introduction"
    assert all(c["order"] == i for i, c in enumerate(chunks))


def test_chunk_ids_are_stable_and_ordered():
    chunks = chunk_document(_parsed(["alpha beta gamma delta"]), "1706.03762")
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "1706.03762:p1:0"
    assert chunks[0]["section"] == "preamble"


def test_empty_and_missing_input_yields_no_chunks():
    assert chunk_document({}, "x") == []
    assert chunk_document({"text": "", "page_texts": ["   "]}, "x") == []
    # OCR-style record without page_texts still chunks from the flat text.
    chunks = chunk_document({"text": "word " * 500}, "ocr-paper")
    assert len(chunks) >= 2
    assert all(c["page"] == 1 for c in chunks)


def test_chunking_failure_returns_empty_not_raise():
    assert chunk_document({"text": None, "page_texts": None, "sections": None}, "x") == []
    assert chunk_document({"sections": [{"no": "offsets"}]}, "x") == []


def test_join_line_break_hyphens_folds_pdf_word_splits():
    assert join_line_break_hyphens("representa-\ntion model") == "representation model"
    assert join_line_break_hyphens("no split here") == "no split here"
    # A real hyphen followed by punctuation/uppercase stays untouched.
    assert join_line_break_hyphens("well-\nKnown cases") == "well-\nKnown cases"


def test_chunk_windows_keep_pdf_hyphen_joins_intact():
    page = "we introduce a new language representa-\ntion model called BERT " * 4
    chunks = chunk_document(_parsed([page]), "1810", target_chars=120, overlap_chars=30)
    joined = "".join(c["text"] for c in chunks)
    assert "representation" in joined
    assert "representa-" not in joined
