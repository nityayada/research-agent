"""Unit tests for theme and relationship detection."""

from unittest.mock import AsyncMock, patch

import pytest

from research_agent.mapping.theme_relationship import (
    _fallback_relationships,
    _fallback_themes,
    detect_relationships,
    detect_themes,
)
from research_agent.models.schemas import PaperInsight, PaperRole


def make_insight(
    paper_id: str, research_area: list[str] | None = None, paper_role: str = "core_method"
) -> PaperInsight:
    return PaperInsight(
        paper_id=paper_id,
        title=f"Paper {paper_id}",
        research_area=research_area or ["test"],
        paper_role=PaperRole(paper_role),
    )


def test_fallback_themes():
    insights = [
        make_insight("1", ["NLP", "RAG"]),
        make_insight("2", ["NLP", "RAG"]),
        make_insight("3", ["Vision"]),
    ]
    themes = _fallback_themes(insights)
    assert len(themes) >= 1
    assert any(t.theme == "NLP" for t in themes)


def test_fallback_themes_coarsens_unique_areas_by_role():
    # Every paper with its own research area produced the degenerate
    # "8 themes, 1 paper each" landscape; must coarsen to role buckets.
    areas = ["A", "B", "C", "D", "E", "F"]
    insights = [
        make_insight(str(i), [a], "core_method" if i % 2 else "survey") for i, a in enumerate(areas)
    ]
    themes = _fallback_themes(insights)
    assert 1 <= len(themes) <= 2
    assert all(len(t.papers) >= 2 for t in themes)


def test_fallback_relationships():
    insights = [
        make_insight("1", ["RAG"]),
        make_insight("2", ["RAG"]),
        make_insight("3", ["Vision"]),
    ]
    rels = _fallback_relationships(insights)
    assert len(rels) >= 1
    assert any(r.source == "1" and r.target == "2" for r in rels)


@pytest.mark.asyncio
async def test_detect_themes():
    insights = [
        make_insight("1", ["RAG"], "core_method"),
        make_insight("2", ["RAG"], "major_improvement"),
    ]

    mock_result = [
        {
            "theme": "Retrieval Quality",
            "description": "Papers about retrieval",
            "papers": ["1", "2"],
            "concepts": ["retrieval"],
        }
    ]

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(
        return_value=(mock_result, {"provider": "groq", "model": "m", "attempts": 1})
    )

    with patch("research_agent.mapping.theme_relationship.get_router", return_value=mock_router):
        themes = await detect_themes(insights)

    assert len(themes) == 1
    assert themes[0].theme == "Retrieval Quality"
    assert "1" in themes[0].papers


@pytest.mark.asyncio
async def test_detect_themes_fallback():
    insights = [
        make_insight("1", ["RAG"]),
    ]

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(side_effect=Exception("LLM failed"))

    with patch("research_agent.mapping.theme_relationship.get_router", return_value=mock_router):
        errors: list[str] = []
        themes = await detect_themes(insights, errors=errors)

    assert len(themes) >= 1
    # The fallback must carry the reason, not fail silently.
    assert any("LLM failed" in e for e in errors)


@pytest.mark.asyncio
async def test_detect_themes_fallback_on_empty_result():
    insights = [
        make_insight("1", ["RAG"]),
        make_insight("2", ["RAG"]),
    ]

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(
        return_value=([], {"provider": "groq", "model": "m", "attempts": 1})
    )

    with patch("research_agent.mapping.theme_relationship.get_router", return_value=mock_router):
        themes = await detect_themes(insights)

    assert len(themes) >= 1
    assert all(t.papers for t in themes)


@pytest.mark.asyncio
async def test_detect_relationships():
    insights = [
        make_insight("1", ["RAG"]),
        make_insight("2", ["RAG"]),
    ]

    mock_result = [
        {
            "source": "1",
            "relation": "improves",
            "target": "2",
            "confidence": 0.9,
            "evidence": ["both discuss retrieval"],
        }
    ]

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(
        return_value=(mock_result, {"provider": "groq", "model": "m", "attempts": 1})
    )

    with patch("research_agent.mapping.theme_relationship.get_router", return_value=mock_router):
        rels = await detect_relationships(insights)

    assert len(rels) == 1
    assert rels[0].source == "1"
    assert rels[0].relation == "improves"
    assert rels[0].target == "2"
    assert rels[0].confidence == 0.9


@pytest.mark.asyncio
async def test_detect_relationships_fallback():
    insights = [
        make_insight("1", ["RAG"]),
        make_insight("2", ["RAG"]),
    ]

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(side_effect=Exception("LLM failed"))

    with patch("research_agent.mapping.theme_relationship.get_router", return_value=mock_router):
        errors: list[str] = []
        rels = await detect_relationships(insights, errors=errors)

    assert len(rels) >= 1
    assert any("LLM failed" in e for e in errors)


@pytest.mark.asyncio
async def test_detect_themes_empty():
    themes = await detect_themes([])
    assert themes == []


@pytest.mark.asyncio
async def test_detect_relationships_empty():
    rels = await detect_relationships([])
    assert rels == []
