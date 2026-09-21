from __future__ import annotations

from research_agent.models.schemas import PaperInsight, PaperRole


def build_timeline(insights: list[PaperInsight]) -> list[dict]:
    """Organize papers chronologically with role and theme context.

    Returns a list of entries sorted by (year, role-priority):
    {year, paper_id, title, role, research_area, milestone}
    Papers without a year sort last.
    """
    role_priority = {
        PaperRole.FOUNDATIONAL: 0,
        PaperRole.SURVEY: 1,
        PaperRole.CORE_METHOD: 2,
        PaperRole.MAJOR_IMPROVEMENT: 3,
        PaperRole.EVALUATION: 4,
        PaperRole.APPLICATION: 5,
        PaperRole.RECENT_DIRECTION: 6,
    }

    def sort_key(i: PaperInsight) -> tuple:
        year = i.year if i.year is not None else 9999
        role_rank = role_priority.get(i.paper_role, 99) if i.paper_role else 99
        return (year, role_rank, i.paper_id)

    entries: list[dict] = []
    for insight in sorted(insights, key=sort_key):
        entries.append(
            {
                "year": insight.year,
                "paper_id": insight.paper_id,
                "title": insight.title,
                "role": insight.paper_role.value if insight.paper_role else None,
                "research_area": insight.research_area,
                "milestone": _milestone_for(insight),
            }
        )
    return entries


def _milestone_for(insight: PaperInsight) -> str:
    role = insight.paper_role.value if insight.paper_role else "paper"
    contribution = insight.main_contribution[0] if insight.main_contribution else insight.key_idea
    if contribution:
        return f"{role}: {contribution}"
    return f"{role}: {insight.title}"
