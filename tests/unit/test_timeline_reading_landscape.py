"""Unit tests for timeline, reading path, and landscape generator."""

from research_agent.mapping.landscape import generate_landscape
from research_agent.mapping.reading_path import generate_reading_path
from research_agent.mapping.timeline import build_timeline
from research_agent.models.schemas import (
    PaperInsight,
    PaperRole,
    Relationship,
    ResearchTheme,
)


def make_insight(
    paper_id: str,
    year: int | None = None,
    role: PaperRole | None = None,
    title: str | None = None,
) -> PaperInsight:
    return PaperInsight(
        paper_id=paper_id,
        title=title or f"Paper {paper_id}",
        year=year,
        paper_role=role,
        key_idea=f"idea-{paper_id}",
        main_contribution=[f"contrib-{paper_id}"],
        research_area=["RAG"],
    )


def test_build_timeline_orders_by_year_then_role():
    insights = [
        make_insight("c", 2022, PaperRole.MAJOR_IMPROVEMENT),
        make_insight("a", 2020, PaperRole.FOUNDATIONAL),
        make_insight("b", 2020, PaperRole.CORE_METHOD),
        make_insight("d", None, PaperRole.SURVEY),
    ]
    timeline = build_timeline(insights)
    assert [e["paper_id"] for e in timeline] == ["a", "b", "c", "d"]
    assert timeline[0]["year"] == 2020
    assert timeline[0]["role"] == "foundational"
    assert "contrib-a" in timeline[0]["milestone"]


def test_build_timeline_empty():
    assert build_timeline([]) == []


def test_reading_path_role_order_and_prereqs():
    insights = [
        make_insight("recent", 2024, PaperRole.RECENT_DIRECTION),
        make_insight("found", 2020, PaperRole.FOUNDATIONAL),
        make_insight("core", 2021, PaperRole.CORE_METHOD),
    ]
    steps = generate_reading_path(insights)
    assert [s.paper_id for s in steps] == ["found", "core", "recent"]
    assert steps[0].prerequisite == []
    assert steps[1].prerequisite == ["found"]
    assert steps[2].prerequisite == ["found", "core"]
    assert steps[0].reason_to_read != ""
    assert steps[0].what_to_learn == "idea-found"


def test_reading_path_empty():
    assert generate_reading_path([]) == []


def test_generate_landscape_structure():
    insights = [
        make_insight("a", 2020, PaperRole.FOUNDATIONAL),
        make_insight("b", 2024, PaperRole.RECENT_DIRECTION),
    ]
    themes = [ResearchTheme(theme="Retrieval", papers=["a", "b"], concepts=["x"])]
    rels = [Relationship(source="a", relation="builds_on", target="b", confidence=0.8)]
    timeline = build_timeline(insights)
    path = generate_reading_path(insights)
    landscape = generate_landscape("RAG", insights, themes, rels, timeline, path)

    assert landscape["topic"] == "RAG"
    assert "2 key papers" in landscape["overview"]
    assert landscape["topic_overview"] == landscape["overview"]
    assert len(landscape["key_papers"]) == 2
    assert len(landscape["themes"]) == 1
    assert len(landscape["relationships"]) == 1
    assert len(landscape["reading_path"]) == 2
    assert len(landscape["timeline"]) == 2
    assert any(p["paper_id"] == "b" for p in landscape["current_directions"])
    assert len(landscape["sources"]) == 2


def test_generate_landscape_empty():
    landscape = generate_landscape("RAG", [], [], [], [], [])
    assert landscape["topic"] == "RAG"
    assert landscape["key_papers"] == []
    assert landscape["current_directions"] == []


def test_generate_landscape_includes_topic_overview():
    insights = [make_insight("a", 2020, PaperRole.FOUNDATIONAL)]
    landscape = generate_landscape(
        "RAG", insights, [], [], [], [], topic_overview="Narrative about RAG."
    )
    assert landscape["topic_overview"] == "Narrative about RAG."
    assert landscape["overview"] != landscape["topic_overview"]
