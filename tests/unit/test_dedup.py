"""Unit tests for deduplication logic."""

from research_agent.discovery.dedup import (
    _fuzzy_key,
    _normalize_title,
    deduplicate,
    normalize_arxiv_id,
)
from research_agent.models.schemas import PaperMetadata


def _make_paper(
    paper_id: str, title: str, authors: list[str] | None = None, published_date: str | None = None
) -> PaperMetadata:
    return PaperMetadata(
        paper_id=paper_id,
        title=title,
        authors=authors or ["Author A"],
        abstract="Test abstract.",
        published_date=published_date,
    )


def test_dedup_by_arxiv_id():
    p1 = _make_paper("2401.12345", "Test Paper", ["Author A"], "2024-01-01")
    p2 = _make_paper("2401.12345v2", "Test Paper", ["Author A"], "2024-01-01")
    unique, removed = deduplicate([p1, p2])
    assert len(unique) == 1
    assert removed == 1


def test_dedup_by_normalized_title():
    p1 = _make_paper("1", "Test Paper Title", ["Author A"])
    p2 = _make_paper("2", "Test Paper Title", ["Author B"])
    unique, removed = deduplicate([p1, p2])
    assert len(unique) == 1
    assert removed == 1


def test_dedup_different_papers():
    p1 = _make_paper("1", "Paper One", ["Author A"], "2024-01-01")
    p2 = _make_paper("2", "Paper Two", ["Author B"], "2024-02-01")
    unique, removed = deduplicate([p1, p2])
    assert len(unique) == 2
    assert removed == 0


def test_dedup_preserves_order():
    p1 = _make_paper("1", "First Paper", ["A"], "2024-01-01")
    p2 = _make_paper("2", "Second Paper", ["B"], "2024-02-01")
    p3 = _make_paper("3", "Third Paper", ["C"], "2024-03-01")
    unique, _ = deduplicate([p1, p2, p3])
    assert unique[0].paper_id == "1"
    assert unique[1].paper_id == "2"
    assert unique[2].paper_id == "3"


def test_normalize_arxiv_id():
    assert normalize_arxiv_id("2401.12345") == "2401.12345"
    assert normalize_arxiv_id("2401.12345v2") == "2401.12345"


def test_normalize_title():
    assert _normalize_title("  Hello  World!  ") == "helloworld"


def test_fuzzy_key():
    p = _make_paper("1", "Test Paper", ["Jane Doe"], "2024-01-01")
    key = _fuzzy_key(p)
    assert "testpaper" in key
    assert "doe" in key
    assert "2024" in key
