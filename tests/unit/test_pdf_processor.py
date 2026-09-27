"""Unit tests for PDF processing."""

from pathlib import Path
from unittest.mock import patch

import pytest

from research_agent.extraction.pdf_processor import (
    _extract_sections,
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

    monkeypatch.setattr(settings, "PARSED_CACHE_DIR", tmp_path / "parsed")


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


def test_extract_sections():
    text = "TITLE\n\nContent of title section.\n\nINTRODUCTION\n\nIntro content."
    sections = _extract_sections(text, 1)
    assert len(sections) >= 2
    assert sections[0]["title"] == "TITLE"
    assert sections[1]["title"] == "INTRODUCTION"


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
    parsed = {"text": "cached body", "sections": [{"title": "Intro", "content": "...", "page": 1}]}
    save_parsed_cache("1706.03762", parsed)
    cached = load_parsed_cache("1706.03762")
    assert cached == parsed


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
    save_parsed_cache(paper.paper_id, {"text": "cached key-idea text", "cached": False})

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
