from __future__ import annotations

from research_agent.models.schemas import (
    PaperInsight,
    PaperRole,
    ReadingStep,
    Relationship,
    ResearchTheme,
)


def generate_landscape(
    topic: str,
    insights: list[PaperInsight],
    themes: list[ResearchTheme],
    relationships: list[Relationship],
    timeline: list[dict],
    reading_path: list[ReadingStep],
    topic_overview: str | None = None,
) -> dict:
    """Combine all mapping outputs into the final research landscape dict.

    ``topic_overview`` (a synthesized, reader-facing narrative) is stored as
    ``"topic_overview"`` when provided; otherwise the field falls back to the
    templated ``overview`` stats line so old runs and degraded runs stay
    renderable.
    """
    years = [i.year for i in insights if i.year is not None]
    year_span = f"{min(years)}-{max(years)}" if years else "unknown period"

    key_papers = [
        {
            "paper_id": i.paper_id,
            "title": i.title,
            "year": i.year,
            "role": i.paper_role.value if i.paper_role else None,
            "why_it_matters": i.main_contribution[0] if i.main_contribution else i.key_idea,
        }
        for i in insights
    ]

    evolution = (
        " -> ".join(str(e["year"]) for e in timeline if e.get("year") is not None)
        or "chronology unavailable"
    )

    current = [
        {"paper_id": i.paper_id, "title": i.title, "key_idea": i.key_idea}
        for i in insights
        if i.paper_role == PaperRole.RECENT_DIRECTION
    ]
    if not current:
        dated = sorted(
            [i for i in insights if i.year is not None],
            key=lambda i: i.year or 0,
            reverse=True,
        )[:3]
        current = [
            {"paper_id": i.paper_id, "title": i.title, "key_idea": i.key_idea} for i in dated
        ]

    sources = [{"paper_id": i.paper_id, "title": i.title, "year": i.year} for i in insights]

    return {
        "topic": topic,
        "overview": (
            f"Research landscape for '{topic}': {len(insights)} key papers "
            f"spanning {year_span}, grouped into {len(themes)} themes with "
            f"{len(relationships)} mapped relationships."
        ),
        "topic_overview": topic_overview or (
            f"Research landscape for '{topic}': {len(insights)} key papers "
            f"spanning {year_span}, grouped into {len(themes)} themes with "
            f"{len(relationships)} mapped relationships."
        ),
        "key_papers": key_papers,
        "themes": [t.model_dump() for t in themes],
        "evolution": evolution,
        "timeline": timeline,
        "relationships": [r.model_dump() for r in relationships],
        "reading_path": [s.model_dump() for s in reading_path],
        "current_directions": current,
        "sources": sources,
    }
