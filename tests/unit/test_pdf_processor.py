"""Unit tests for PDF processing."""

from pathlib import Path
from unittest.mock import patch

import pytest

from research_agent.extraction.pdf_processor import (
    EXTRACTOR_VERSION,
    _detect_headings,
    _extract_sections,
    _locate_sections,
    _page_rich_lines,
    check_quality,
    download_pdf,
    extract_paper_document,
    load_parsed_cache,
    parse_pdf,
    process_paper,
    save_parsed_cache,
)
from research_agent.models.schemas import PaperMetadata


@pytest.fixture(autouse=True)
def _isolated_parsed_cache(tmp_path, monkeypatch):
    """Point the parsed-text cache at a temp dir so tests never write into the
    repo's data/parsed (and never leak cached papers between tests)."""
    from research_agent.config.settings import settings
    from research_agent.storage import db as store

    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path / "parsed")
    # Same for the durable SQLite mirror: process_paper now reads/writes it.
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    store.init_db()


@pytest.fixture
def sample_pdf_bytes():
    import tempfile

    import fitz

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.pdf"
        doc = fitz.open()
        page = doc.new_page()
        long_text = (
            "Title\n\n"
            + "Abstract text here. " * 100
            + "\n\n"
            + "Introduction\n\n"
            + "This is the introduction section. " * 100
        )
        page.insert_text((50, 50), long_text)
        page.insert_text((50, 200), "Figure 1: A diagram")
        doc.save(str(path))
        doc.close()
        yield path


def test_extract_sections_rejects_table_fragments():
    """Regression: the old ALL-CAPS rule matched table cells (BLEU, O(1),
    <EOS>) as sections. Only numbered/known headings count now."""
    text = (
        "O(1)\n\nBLEU\n\nEN-DE\n\n<EOS>\n\n100K\n\n"
        "1\nIntroduction\n\nIntro content here.\n\n"
        "2\nModel Architecture\n\nModel content."
    )
    sections = _extract_sections(text, 1)
    assert [s["title"] for s in sections] == ["Introduction", "Model Architecture"]
    assert sections[0]["number"] == "1"
    assert sections[0]["level"] == 1
    assert "Intro content" in sections[0]["content"]
    # Offsets are exact: a two-line section spans its number line through its
    # title, so slices round-trip against the flat text.
    start, end = sections[0]["char_start"], sections[0]["char_end"]
    assert text[start:end] == "1\nIntroduction"
    assert text[sections[1]["char_start"] : sections[1]["char_start"] + 1] == "2"
    assert text[sections[1]["char_start"] : sections[1]["char_end"]].endswith("Model Architecture")


def test_extract_sections_numbered_hierarchy_and_known():
    text = (
        "Abstract\n\nThe abstract text.\n\n"
        "1\nIntroduction\n\nIntro.\n\n"
        "3.2.1\nScaled Dot-Product Attention\n\nAttention details.\n\n"
        "5\nTraining\n\nTraining intro.\n\n"
        "References\n\n[1] Someone, 2017.\n"
    )
    sections = _extract_sections(text, 1)
    by_title = {s["title"]: s for s in sections}
    assert by_title["Scaled Dot-Product Attention"]["number"] == "3.2.1"
    assert by_title["Scaled Dot-Product Attention"]["level"] == 3
    assert by_title["Training"]["number"] == "5"
    assert by_title["Abstract"]["number"] is None
    assert "Attention details" in by_title["Scaled Dot-Product Attention"]["content"]
    assert by_title["References"]["page"] == 1


def test_extract_sections_rejects_table_measurements_and_bare_table_words():
    """Table rows ('23.75' + 'Deep-Att + PosUnk [39]', BLEU scores) and bare
    table labels ('Model', 'Training' without a number) are not sections."""
    text = (
        "5\nTraining\n\nReal training intro.\n\n"
        "23.75\nDeep-Att + PosUnk [39]\n\n"
        "39.2\n1.0 · 1020\n\n"
        "Model\n\n"
        "Training\n\n"
    )
    sections = _extract_sections(text, 1)
    assert [s["title"] for s in sections] == ["Training"]
    assert sections[0]["number"] == "5"


def test_extract_sections_real_transformer_excerpt():
    """Real flat-text excerpt shaped like 1706.03762 (number and title on
    separate lines, arXiv stamp, table rows mixed in)."""
    text = (
        "31st Conference on Neural Information Processing Systems (NIPS 2017).\n"
        "arXiv:1706.03762v7 [cs.CL] 2 Aug 2023\n\n"
        "1\nIntroduction\nRecurrent neural networks have been established.\n\n"
        "2\nBackground\nSome background text here.\n\n"
        "3\nModel Architecture\n3.1\nEncoder and Decoder Stacks\nThe encoder is composed.\n\n"
        "Table 1: Maximum path lengths.\n\n"
        "O(1)\n\nBLEU\n\n"
        "5.1\nTraining Data and Batching\nWe trained on WMT data.\n\n"
        "6.2\nModel Variations\nTo evaluate we measured variations.\n\n"
        "7\nConclusion\nWe presented the Transformer.\n"
    )
    titles = [s["title"] for s in _extract_sections(text, 1)]
    assert titles == [
        "Introduction",
        "Background",
        "Model Architecture",
        "Encoder and Decoder Stacks",
        "Training Data and Batching",
        "Model Variations",
        "Conclusion",
    ]


def test_detect_headings_font_aware_with_offsets(tmp_path):
    """Synthetic PDF: 16pt '1'/'Introduction' is a heading, 10pt 'BLEU' is
    not; the located span must round-trip to '1\\nIntroduction'."""
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    y = 50
    page.insert_text((50, y), "1", fontsize=16)
    y += 22
    page.insert_text((50, y), "Introduction", fontsize=16)
    y += 22
    page.insert_text(
        (50, y), "Body text here with quite a few words to look like a paragraph.", fontsize=10
    )
    y += 16
    page.insert_text((50, y), "BLEU", fontsize=10)
    y += 16
    page.insert_text((50, y), "More body text continuing the paragraph on and on.", fontsize=10)
    flat = page.get_text("text")
    rich = _page_rich_lines(page)
    doc.close()

    from research_agent.extraction.pdf_processor import _body_font_size

    headings = _detect_headings([rich], _body_font_size(rich))
    assert [(h["number"], h["title"]) for h in headings] == [("1", "Introduction")]
    located = _locate_sections(headings, flat)
    assert len(located) == 1
    start, end = located[0]["char_start"], located[0]["char_end"]
    # char span covers the title; the number line sits immediately before it.
    assert flat[start:end] == "Introduction"
    assert flat[start - 2 : start] == "1\n"
    assert located[0]["page"] == 1
    assert "Body text here" in located[0]["content"]


def test_parse_pdf_sections_are_real_headings(tmp_path):
    """End-to-end parse_pdf on a synthetic paper: real sections found, table
    fragments excluded, offsets verifiable against the flat text."""
    import fitz

    path = tmp_path / "paper.pdf"
    doc = fitz.open()
    page = doc.new_page()
    y = 50
    for line, size in [
        ("Abstract", 14),
        ("The abstract of this synthetic test paper.", 10),
        ("1", 14),
        ("Introduction", 14),
        ("Introductory paragraph with enough words to be body text.", 10),
        ("BLEU", 10),
        ("<EOS>", 10),
        ("2", 14),
        ("Results", 14),
        ("Results paragraph with enough words to be body text here.", 10),
    ]:
        page.insert_text((50, y), line, fontsize=size)
        y += 20
    doc.save(str(path))
    doc.close()

    parsed = parse_pdf(path)
    titles = [s["title"] for s in parsed["sections"]]
    assert titles == ["Abstract", "Introduction", "Results"]
    for section in parsed["sections"]:
        start, end = section["char_start"], section["char_end"]
        assert start is not None and parsed["text"][start:end].endswith(section["title"])


def test_check_quality_passed():
    parsed = {
        "text": "A" * 600,
        "page_count": 3,
        "sections": [
            {"title": "Abstract", "content": "...", "page": 1},
            {"title": "Introduction", "content": "...", "page": 2},
        ],
    }
    quality = check_quality(parsed)
    assert quality["passed"] is True


def test_check_quality_insufficient():
    parsed = {
        "text": "short",
        "page_count": 1,
        "sections": [],
    }
    quality = check_quality(parsed)
    assert quality["passed"] is False
    assert quality["sufficient_text"] is False


def test_extract_paper_document():
    parsed = {
        "metadata": {"title": "Test Paper"},
        "text": "Full text.",
        "page_texts": ["Page 1 text."],
        "sections": [{"title": "Abstract", "content": "...", "page": 1}],
        "tables": [],
        "figures": [],
        "captions": [],
        "page_count": 1,
        "ocr_used": False,
    }
    doc = extract_paper_document(parsed)
    assert doc["title"] == "Test Paper"
    assert doc["ocr_used"] is False
    assert len(doc["sections"]) == 1


def test_parse_pdf_invalid_path():
    with pytest.raises(FileNotFoundError):
        parse_pdf("/nonexistent/path/to/file.pdf")


def test_download_pdf_uses_curl(tmp_path):
    from unittest.mock import MagicMock

    paper = PaperMetadata(
        paper_id="1",
        title="Test Paper",
        authors=["Author"],
        abstract="Test abstract.",
        pdf_url="https://arxiv.org/pdf/2401.12345.pdf",
    )
    dest = tmp_path / "2401.12345.pdf"
    dest.write_bytes(b"%PDF-1.4 fake")

    proc = MagicMock()
    proc.returncode = 0
    proc.stderr = ""

    with (
        patch(
            "research_agent.extraction.pdf_processor._find_curl",
            return_value="/usr/bin/curl",
        ),
        patch(
            "research_agent.extraction.pdf_processor.subprocess.run",
            return_value=proc,
        ) as mock_run,
    ):
        result = download_pdf(paper.pdf_url, dest=dest)
    assert result == dest
    args = mock_run.call_args[0][0]
    assert args[0] == "/usr/bin/curl"
    assert "https://arxiv.org/pdf/2401.12345.pdf" in args


def test_download_pdf_curl_failure_raises(tmp_path):
    from unittest.mock import MagicMock

    dest = tmp_path / "2401.12345.pdf"
    proc = MagicMock()
    proc.returncode = 22
    proc.stderr = "HTTP error"

    with (
        patch(
            "research_agent.extraction.pdf_processor._find_curl",
            return_value="/usr/bin/curl",
        ),
        patch(
            "research_agent.extraction.pdf_processor.subprocess.run",
            return_value=proc,
        ),
        pytest.raises(RuntimeError, match="Failed to download PDF"),
    ):
        download_pdf("https://arxiv.org/pdf/2401.12345.pdf", dest=dest)


def test_download_pdf_missing_curl_raises(tmp_path):
    with (
        patch(
            "research_agent.extraction.pdf_processor._find_curl",
            return_value=None,
        ),
        pytest.raises(RuntimeError, match="curl is required"),
    ):
        download_pdf("https://arxiv.org/pdf/2401.12345.pdf", dest=tmp_path / "x.pdf")


def test_download_pdf_timeout_raises(tmp_path):
    import subprocess

    with (
        patch(
            "research_agent.extraction.pdf_processor._find_curl",
            return_value="/usr/bin/curl",
        ),
        patch(
            "research_agent.extraction.pdf_processor.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="curl", timeout=70),
        ),
        pytest.raises(RuntimeError, match="timed out"),
    ):
        download_pdf("https://arxiv.org/pdf/2401.12345.pdf", dest=tmp_path / "x.pdf")


@pytest.mark.asyncio
async def test_process_paper():
    paper = PaperMetadata(
        paper_id="1",
        title="Test Paper",
        authors=["Author"],
        abstract="Test abstract.",
        pdf_url="https://arxiv.org/pdf/2401.12345.pdf",
    )
    with patch("research_agent.extraction.pdf_processor.download_pdf") as mock_dl:
        mock_path = Path("/tmp/test.pdf")
        mock_dl.return_value = mock_path
        with patch("research_agent.extraction.pdf_processor.parse_pdf") as mock_parse:
            mock_parse.return_value = {
                "metadata": {"title": "Test Paper"},
                "text": "Full text content here with enough characters to pass quality check.",
                "page_texts": ["Page text."],
                "sections": [{"title": "Abstract", "content": "...", "page": 1}],
                "tables": [],
                "figures": [],
                "captions": [],
                "page_count": 1,
                "ocr_used": False,
            }
            with patch("research_agent.extraction.pdf_processor.check_quality") as mock_quality:
                mock_quality.return_value = {
                    "passed": True,
                    "sufficient_text": True,
                    "section_count": 1,
                }
                result = process_paper(paper)
    assert result is not None
    assert "text" in result


@pytest.mark.asyncio
async def test_process_paper_mirrors_disk_cache_hit_into_sqlite():
    """A paper served from the on-disk parsed cache must still land in the
    durable store: papers.full_text is what the evidence harness verifies
    quotes against, so an empty column would silently disable that check."""
    from research_agent.storage import db as store

    paper = PaperMetadata(
        paper_id="1706.03762",
        title="Attention Is All You Need",
        authors=["Author"],
        abstract="Test abstract.",
        pdf_url="https://arxiv.org/pdf/1706.03762.pdf",
    )
    save_parsed_cache(
        paper.paper_id,
        {
            "text": "Full text content here with enough characters to pass quality.",
            "page_texts": ["Page text."],
            "sections": [{"title": "Abstract", "content": "...", "page": 1}],
            "page_count": 1,
            "pdf_sha256": "abc123",
            "extractor_version": EXTRACTOR_VERSION,
        },
    )
    with patch(
        "research_agent.extraction.pdf_processor.download_pdf"
    ) as mock_dl:
        result = process_paper(paper)
    assert result["cached"] is True
    mock_dl.assert_not_called()
    with store.session_scope() as session:
        row = session.query(store.PaperModel).filter_by(paper_id="1706.03762").one()
        assert "Full text content" in row.full_text
        assert row.extractor_version == EXTRACTOR_VERSION


@pytest.mark.asyncio
async def test_process_paper_ocr_fallback():
    paper = PaperMetadata(
        paper_id="1",
        title="Test Paper",
        authors=["Author"],
        abstract="Test abstract.",
        pdf_url="https://arxiv.org/pdf/2401.12345.pdf",
    )
    with patch("research_agent.extraction.pdf_processor.download_pdf") as mock_dl:
        mock_path = Path("/tmp/test.pdf")
        mock_dl.return_value = mock_path
        with patch("research_agent.extraction.pdf_processor.parse_pdf") as mock_parse:
            mock_parse.return_value = {
                "metadata": {"title": "Test Paper"},
                "text": "short",
                "page_texts": [],
                "sections": [],
                "tables": [],
                "figures": [],
                "captions": [],
                "page_count": 1,
                "ocr_used": False,
            }
            with patch("research_agent.extraction.pdf_processor.check_quality") as mock_quality:
                mock_quality.return_value = {
                    "passed": False,
                    "sufficient_text": False,
                    "section_count": 0,
                }
                with patch("research_agent.extraction.pdf_processor.ocr_fallback") as mock_ocr:
                    mock_ocr.return_value = {
                        "text": "OCR recovered text.",
                        "source_path": "/tmp/test.pdf",
                        "method": "ocr",
                    }
                    result = process_paper(paper)
    assert result is not None
    assert "OCR recovered text." in str(result)


def test_process_paper_leaves_no_pdf_behind():
    """arXiv ToU: PDFs must not be persistently stored (transient temp only)."""
    import tempfile

    paper = PaperMetadata(
        paper_id="2401.12345",
        title="Test Paper",
        authors=["Author"],
        abstract="Test abstract.",
        pdf_url="https://arxiv.org/pdf/2401.12345.pdf",
    )
    download_dests: list[Path] = []

    def fake_download(url: str, dest: Path) -> Path:
        download_dests.append(dest)
        dest.write_bytes(b"%PDF-1.4 fake")
        return dest

    good_parse = {
        "metadata": {"title": "Test Paper"},
        "text": "x" * 600,
        "page_texts": ["Page text."],
        "sections": [
            {"title": "A", "content": "...", "page": 1},
            {"title": "B", "content": "...", "page": 1},
        ],
        "tables": [],
        "figures": [],
        "captions": [],
        "page_count": 1,
        "ocr_used": False,
    }
    with (
        patch(
            "research_agent.extraction.pdf_processor.download_pdf",
            side_effect=fake_download,
        ),
        patch(
            "research_agent.extraction.pdf_processor.parse_pdf",
            return_value=good_parse,
        ),
    ):
        result = process_paper(paper)
    assert result is not None
    assert len(download_dests) == 1
    # Destination was inside a temp dir, and it is gone after processing.
    assert tempfile.gettempdir() in str(download_dests[0])
    assert not download_dests[0].exists()


def test_parsed_cache_roundtrip(tmp_path, monkeypatch):
    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path / "parsed")
    assert load_parsed_cache("1706.03762") is None
    parsed = {
        "text": "cached body",
        "sections": [{"title": "Intro", "content": "...", "page": 1}],
        "extractor_version": EXTRACTOR_VERSION,
    }
    save_parsed_cache("1706.03762", parsed)
    cached = load_parsed_cache("1706.03762")
    assert cached == parsed


def test_parsed_cache_rejects_stale_extractor_version(tmp_path, monkeypatch):
    """Records stamped with an older parser generation (e.g. the all-caps
    'sections') are treated as a miss so they get re-parsed, not reused."""
    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path / "parsed")
    save_parsed_cache("old", {"text": "stale", "extractor_version": "1"})
    assert load_parsed_cache("old") is None
    save_parsed_cache("noversion", {"text": "stale"})
    assert load_parsed_cache("noversion") is None


def test_parsed_cache_strips_dead_source_path(tmp_path, monkeypatch):
    """Older records persisted a temp-dir PDF path that no longer exists; it
    must not leak back to callers (retries use stored text, not the PDF)."""
    import json

    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path / "parsed")
    cache_dir = tmp_path / "parsed"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "1706.03762.json").write_text(
        json.dumps(
            {
                "text": "body",
                "extractor_version": EXTRACTOR_VERSION,
                "source_path": "/tmp/rag_paper_dead/1706.03762.pdf",
            }
        ),
        encoding="utf-8",
    )
    cached = load_parsed_cache("1706.03762")
    assert cached is not None
    assert "source_path" not in cached


def test_parsed_cache_corrupt_file_returns_none(tmp_path, monkeypatch):
    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path / "parsed")
    cache_dir = tmp_path / "parsed"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "bad.json").write_text("{not json", encoding="utf-8")
    assert load_parsed_cache("bad") is None


@patch("research_agent.extraction.pdf_processor.download_pdf")
def test_process_paper_reuses_cache_without_download(mock_dl, tmp_path, monkeypatch):
    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path / "parsed")
    paper = PaperMetadata(
        paper_id="1706.03762",
        title="Attention Is All You Need",
        authors=["Author"],
        abstract="Test abstract.",
        pdf_url="https://arxiv.org/pdf/1706.03762.pdf",
    )
    save_parsed_cache(
        paper.paper_id, {"text": "cached key-idea text", "extractor_version": EXTRACTOR_VERSION}
    )

    result = process_paper(paper)
    assert result["text"] == "cached key-idea text"
    assert result["cached"] is True
    mock_dl.assert_not_called()


@patch("research_agent.extraction.pdf_processor.ocr_fallback")
def test_process_paper_populates_cache_on_success(mock_ocr, tmp_path, monkeypatch):
    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path / "parsed")
    paper = PaperMetadata(
        paper_id="2401.00001",
        title="Test Paper",
        authors=["Author"],
        abstract="Test abstract.",
        pdf_url="https://arxiv.org/pdf/2401.00001.pdf",
    )
    good_parse = {
        "metadata": {"title": "Test Paper"},
        "text": "x" * 600,
        "page_texts": ["Page text."],
        "sections": [
            {"title": "A", "content": "...", "page": 1},
            {"title": "B", "content": "...", "page": 1},
        ],
        "tables": [],
        "figures": [],
        "captions": [],
        "page_count": 1,
        "ocr_used": False,
    }
    with (
        patch(
            "research_agent.extraction.pdf_processor.download_pdf",
            return_value=Path("/tmp/test.pdf"),
        ),
        patch(
            "research_agent.extraction.pdf_processor.parse_pdf",
            return_value=good_parse,
        ),
        patch("research_agent.extraction.pdf_processor.check_quality") as mock_quality,
    ):
        mock_quality.return_value = {"passed": True, "sufficient_text": True, "section_count": 2}
        first = process_paper(paper)
    assert first["cached"] is False
    # Second pass reads from cache (download must not happen again).
    with patch(
        "research_agent.extraction.pdf_processor.download_pdf",
        side_effect=AssertionError("should reuse cache"),
    ):
        second = process_paper(paper)
    assert second["text"] == good_parse["text"]
    assert second["cached"] is True


def test_process_paper_stamps_provenance_and_drops_source_path(tmp_path):
    """The persisted record carries hash/timestamp/parser generation (what
    makes LLM retries reusable), never the deleted temp PDF path."""
    import hashlib

    paper = PaperMetadata(
        paper_id="2401.99999",
        title="Test Paper",
        authors=["Author"],
        abstract="Test abstract.",
        pdf_url="https://arxiv.org/pdf/2401.99999.pdf",
    )
    body = b"%PDF-1.4 fake-bytes"

    def fake_download(url: str, dest: Path) -> Path:
        dest.write_bytes(body)
        return dest

    good_parse = {
        "metadata": {"title": "Test Paper"},
        "text": "x" * 600,
        "page_texts": ["Page text."],
        "sections": [{"title": "A", "content": "...", "page": 1}],
        "tables": [],
        "figures": [],
        "captions": [],
        "page_count": 1,
        "source_path": str(tmp_path / "doomed.pdf"),
    }
    with (
        patch(
            "research_agent.extraction.pdf_processor.download_pdf",
            side_effect=fake_download,
        ),
        patch(
            "research_agent.extraction.pdf_processor.parse_pdf",
            return_value=good_parse,
        ),
        patch("research_agent.extraction.pdf_processor.check_quality") as mock_quality,
    ):
        mock_quality.return_value = {"passed": True, "sufficient_text": True, "section_count": 1}
        result = process_paper(paper)
    assert result["pdf_sha256"] == hashlib.sha256(body).hexdigest()
    assert result["extractor_version"] == EXTRACTOR_VERSION
    assert result["extracted_at"]
    assert "source_path" not in result


def test_download_pdf_sends_user_agent(tmp_path):
    from unittest.mock import MagicMock

    dest = tmp_path / "2401.12345.pdf"
    dest.write_bytes(b"%PDF-1.4 fake")
    proc = MagicMock()
    proc.returncode = 0
    proc.stderr = ""

    with (
        patch(
            "research_agent.extraction.pdf_processor._find_curl",
            return_value="/usr/bin/curl",
        ),
        patch(
            "research_agent.extraction.pdf_processor.subprocess.run",
            return_value=proc,
        ) as mock_run,
    ):
        download_pdf("https://arxiv.org/pdf/2401.12345.pdf", dest=dest)
    args = mock_run.call_args[0][0]
    assert "-A" in args
    assert args[args.index("-A") + 1].startswith("ResearchAgent/")


def test_process_paper_reuses_sqlite_without_json_or_download(tmp_path, monkeypatch):
    """The durable SQLite mirror serves a second run even when the JSON cache
    is gone: no download, no re-parse — the LLM-retry path."""
    import shutil

    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path / "parsed")
    paper = PaperMetadata(
        paper_id="2401.77777",
        title="Durable Paper",
        authors=["Author"],
        abstract="Test abstract.",
        pdf_url="https://arxiv.org/pdf/2401.77777.pdf",
    )
    good_parse = {
        "metadata": {"title": "Durable Paper"},
        "text": "durable body words " * 60,
        "page_texts": ["durable body words " * 60],
        "sections": [{"title": "Introduction", "content": "...", "page": 1}],
        "tables": [],
        "figures": [],
        "captions": [],
        "page_count": 1,
        "ocr_used": False,
    }
    dest_holder: list[Path] = []

    def fake_download(url: str, dest: Path) -> Path:
        dest_holder.append(dest)
        dest.write_bytes(b"%PDF-1.4 fake")
        return dest

    with (
        patch(
            "research_agent.extraction.pdf_processor.download_pdf",
            side_effect=fake_download,
        ),
        patch(
            "research_agent.extraction.pdf_processor.parse_pdf",
            return_value=dict(good_parse),
        ),
        patch("research_agent.extraction.pdf_processor.check_quality") as mock_quality,
    ):
        mock_quality.return_value = {"passed": True, "sufficient_text": True, "section_count": 1}
        first = process_paper(paper)
    assert first["cached"] is False
    assert len(dest_holder) == 1

    # Wipe the JSON cache entirely: SQLite alone must serve the rerun.
    shutil.rmtree(tmp_path / "parsed")
    with (
        patch(
            "research_agent.extraction.pdf_processor.download_pdf",
            side_effect=AssertionError("must reuse stored extraction"),
        ),
        patch(
            "research_agent.extraction.pdf_processor.parse_pdf",
            side_effect=AssertionError("must reuse stored extraction"),
        ),
    ):
        second = process_paper(paper)
    assert second["cached"] is True
    assert second["text"] == good_parse["text"]
    assert second["extractor_version"] == EXTRACTOR_VERSION
