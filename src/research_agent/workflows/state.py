from __future__ import annotations

from typing import Any

from typing_extensions import TypedDict

from research_agent.models.schemas import (
    PaperInsight,
    PaperMetadata,
    ReadingStep,
    Relationship,
    ResearchTheme,
)


class ResearchWorkflowState(TypedDict, total=False):
    topic: str
    run_id: str | None
    expanded_queries: list[str]
    canonical_titles: list[str]
    candidate_papers: list[PaperMetadata]
    ranked_papers: list[PaperMetadata]
    selected_papers: list[PaperMetadata]
    documents: list[dict]
    paper_insights: list[PaperInsight]
    themes: list[ResearchTheme]
    relationships: list[Relationship]
    timeline: list[dict]
    reading_path: list[ReadingStep]
    research_landscape: dict[str, Any]
    errors: list[str]
    run_metadata: dict[str, Any]


def initial_state(topic: str, run_id: str | None = None) -> ResearchWorkflowState:
    return {
        "topic": topic,
        "run_id": run_id,
        "expanded_queries": [],
        "canonical_titles": [],
        "candidate_papers": [],
        "ranked_papers": [],
        "selected_papers": [],
        "documents": [],
        "paper_insights": [],
        "themes": [],
        "relationships": [],
        "timeline": [],
        "reading_path": [],
        "research_landscape": {},
        "errors": [],
        "run_metadata": {},
    }
