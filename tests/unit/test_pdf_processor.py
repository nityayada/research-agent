"""Unit tests for PDF processing."""

from pathlib import Path
from unittest.mock import patch

import pytest

from research_agent.extraction.pdf_processor import (
    _extract_sections,
    check_quality,
    download_pdf,
    extract_paper_document,
    parse_pdf,
    process_paper,
)
from research_agent.models.schemas import PaperMetadata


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


def test_download_pdf():
    paper = PaperMetadata(
        paper_id="1",
        title="Test Paper",
        authors=["Author"],
        abstract="Test abstract.",
        pdf_url="https://arxiv.org/pdf/2401.12345.pdf",
    )
    with (
        patch(
            "research_agent.extraction.pdf_processor.urlretrieve",
        ) as mock_url,
        patch(
            "research_agent.extraction.pdf_processor.settings",
        ) as mock_settings,
    ):
        mock_settings.DATA_DIR = Path("/tmp")
        download_pdf(paper.pdf_url)
        mock_url.assert_called_once()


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
