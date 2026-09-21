from __future__ import annotations

from research_agent.models.schemas import PaperInsight, PaperRole, ReadingStep

_ROLE_ORDER = [
    PaperRole.FOUNDATIONAL,
    PaperRole.SURVEY,
    PaperRole.CORE_METHOD,
    PaperRole.MAJOR_IMPROVEMENT,
    PaperRole.EVALUATION,
    PaperRole.APPLICATION,
    PaperRole.RECENT_DIRECTION,
]

_ROLE_REASON = {
    PaperRole.FOUNDATIONAL: "Start here: establishes the core problem and vocabulary.",
    PaperRole.SURVEY: "Read early: maps the field so later papers make sense.",
    PaperRole.CORE_METHOD: "Core method: the central technique others build on.",
    PaperRole.MAJOR_IMPROVEMENT: "Major improvement: shows how the core method was advanced.",
    PaperRole.EVALUATION: "Evaluation: teaches how results are measured and compared.",
    PaperRole.APPLICATION: "Application: shows the method applied in practice.",
    PaperRole.RECENT_DIRECTION: "Current direction: where the field is heading now.",
}


def generate_reading_path(insights: list[PaperInsight]) -> list[ReadingStep]:
    """Order papers Foundation -> Survey -> Core -> Improvements -> Eval -> App -> Recent.

    Within the same role, earlier years come first. Each step records
    prerequisites (all previous paper ids) so a learner can follow linearly.
    """
    rank = {role: idx for idx, role in enumerate(_ROLE_ORDER)}

    def sort_key(i: PaperInsight) -> tuple:
        role_rank = rank.get(i.paper_role, 99) if i.paper_role else 99
        year = i.year if i.year is not None else 9999
        return (role_rank, year, i.paper_id)

    ordered = sorted(insights, key=sort_key)
    steps: list[ReadingStep] = []
    seen_ids: list[str] = []
    for insight in ordered:
        reason = (
            _ROLE_REASON.get(insight.paper_role, "Builds on previous papers.")
            if insight.paper_role
            else "Builds on previous papers."
        )
        what = insight.key_idea or (
            insight.main_contribution[0] if insight.main_contribution else insight.title
        )
        steps.append(
            ReadingStep(
                paper_id=insight.paper_id,
                title=insight.title,
                reason_to_read=reason,
                prerequisite=list(seen_ids),
                what_to_learn=what,
            )
        )
        seen_ids.append(insight.paper_id)
    return steps
