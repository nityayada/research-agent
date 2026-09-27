from __future__ import annotations

from research_agent.llm.router import get_router
from research_agent.models.schemas import PaperInsight, Relationship, ResearchTheme

_THEME_PROMPT = """Given a set of research papers with their extracted insights, identify the major research themes that emerge across them.

Papers:
{papers_json}

For each theme, identify:
- A concise theme name
- A brief description
- Which papers belong to this theme
- Key concepts associated with this theme

Return a JSON array of theme objects."""

_RELATIONSHIP_PROMPT = """Given a set of research papers with their extracted insights, identify meaningful relationships between pairs of papers.

Papers:
{papers_json}

For each pair of papers that have a relationship, identify:
- The source paper ID
- The target paper ID
- The relationship type (introduces, extends, improves, builds_on, compares_with, evaluates, addresses, alternative_to)
- A confidence score
- Brief evidence

Return a JSON array of relationship objects."""


async def detect_themes(
    insights: list[PaperInsight],
    errors: list[str] | None = None,
) -> list[ResearchTheme]:
    """Detect themes; on LLM failure returns the deterministic fallback AND
    appends the reason to `errors` (when given) so the pipeline can say why
    instead of silently rendering a "general" theme."""
    router = get_router()

    papers_json = [
        {
            "paper_id": i.paper_id,
            "title": i.title,
            "method": i.method,
            "research_area": i.research_area,
            "key_idea": i.key_idea,
            "paper_role": i.paper_role.value if i.paper_role else None,
            "related_concepts": i.related_concepts,
        }
        for i in insights
    ]

    try:
        result, _prov = await router.complete_json(
            # Single user message (persona merged in): gpt-oss-class
            # models are instructed to avoid system prompts on Groq.
            messages=[
                {
                    "role": "user",
                    "content": (
                        "You are an academic research analyst that identifies "
                        "research themes across papers.\n\n"
                        + _THEME_PROMPT.format(
                            papers_json=__import__("json").dumps(papers_json, indent=2)
                        )
                    ),
                },
            ],
            response_schema={
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "theme": {"type": "string"},
                        "description": {"type": "string"},
                        "papers": {"type": "array", "items": {"type": "string"}},
                        "concepts": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["theme", "description", "papers", "concepts"],
                },
            },
            max_tokens=4096,
            temperature=0.5,
            stage="themes",
        )

        themes = [
            ResearchTheme(
                theme=t.get("theme", ""),
                description=t.get("description", ""),
                papers=t.get("papers", []),
                concepts=t.get("concepts", []),
            )
            for t in result
        ]
        return themes if themes else _fallback_themes(insights)
    except Exception as exc:  # noqa: BLE001
        if errors is not None:
            errors.append(f"{type(exc).__name__}: {exc}")
        return _fallback_themes(insights)


def _fallback_themes(insights: list[PaperInsight]) -> list[ResearchTheme]:
    def group_by(keyf):
        themes: dict[str, set] = {}
        for insight in insights:
            key = keyf(insight)
            themes.setdefault(key, set()).add(insight.paper_id)
        return themes

    def as_themes(groups) -> list[ResearchTheme]:
        return [
            ResearchTheme(
                theme=name,
                description=f"Papers related to {name}",
                papers=sorted(papers),
                concepts=[],
            )
            for name, papers in groups.items()
            if papers
        ]

    def by_area(insight: PaperInsight) -> str:
        if insight.research_area:
            return insight.research_area[0]
        if insight.paper_role:
            return insight.paper_role.value
        return "general"

    def by_role(insight: PaperInsight) -> str:
        return insight.paper_role.value if insight.paper_role else "general"

    # Per-paper research areas often yield one-paper buckets (degenerate
    # "8 themes, 1 paper each"). When *every* paper lands in its own bucket,
    # coarsen to role-based groups so a fallback landscape stays readable.
    area_groups = group_by(by_area)
    if len(area_groups) >= len(insights) and len(area_groups) > 1:
        return as_themes(group_by(by_role))
    return as_themes(area_groups)


async def detect_relationships(
    insights: list[PaperInsight],
    errors: list[str] | None = None,
) -> list[Relationship]:
    router = get_router()

    papers_json = [
        {
            "paper_id": i.paper_id,
            "title": i.title,
            "method": i.method,
            "key_idea": i.key_idea,
            "main_contribution": i.main_contribution,
            "research_area": i.research_area,
            "related_concepts": i.related_concepts,
        }
        for i in insights
    ]

    try:
        result, _prov = await router.complete_json(
            # Single user message (persona merged in): gpt-oss-class
            # models are instructed to avoid system prompts on Groq.
            messages=[
                {
                    "role": "user",
                    "content": (
                        "You are an academic research analyst that identifies "
                        "relationships between papers.\n\n"
                        + _RELATIONSHIP_PROMPT.format(
                            papers_json=__import__("json").dumps(papers_json, indent=2)
                        )
                    ),
                },
            ],
            response_schema={
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string"},
                        "relation": {
                            "type": "string",
                            "enum": [
                                "introduces",
                                "extends",
                                "improves",
                                "builds_on",
                                "compares_with",
                                "evaluates",
                                "addresses",
                                "alternative_to",
                            ],
                        },
                        "target": {"type": "string"},
                        "confidence": {"type": "number"},
                        "evidence": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["source", "relation", "target", "confidence"],
                },
            },
            max_tokens=4096,
            temperature=0.5,
            stage="relationships",
        )

        return [
            Relationship(
                source=r.get("source", ""),
                relation=r.get("relation", "addresses"),
                target=r.get("target", ""),
                confidence=r.get("confidence", 0.0),
                evidence=[
                    e if isinstance(e, dict) else {"claim": str(e)} for e in r.get("evidence", [])
                ],
            )
            for r in result
        ]
    except Exception as exc:  # noqa: BLE001
        if errors is not None:
            errors.append(f"{type(exc).__name__}: {exc}")
        return _fallback_relationships(insights)


def _fallback_relationships(insights: list[PaperInsight]) -> list[Relationship]:
    relationships: list[Relationship] = []
    for i, insight in enumerate(insights):
        for j, other in enumerate(insights):
            if i >= j:
                continue
            if set(insight.research_area) & set(other.research_area):
                relationships.append(
                    Relationship(
                        source=insight.paper_id,
                        relation="addresses",
                        target=other.paper_id,
                        confidence=0.5,
                        evidence=[],
                    )
                )
    return relationships
