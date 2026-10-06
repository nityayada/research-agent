from __future__ import annotations

from typing import Any

from typing_extensions import TypedDict

from research_agent.config.settings import settings
from research_agent.models.schemas import (
    CorpusContext,
    PaperInsight,
    PaperMetadata,
    ReadingStep,
    Relationship,
    ResearchTheme,
)


class ResearchWorkflowState(TypedDict, total=False):
    topic: str
    run_id: str | None
    # "paper" = the query named one paper exactly (single-paper analysis);
    # "field" = the query names a topic and earns a multi-paper landscape.
    run_mode: str
    # Corpus profile that sizes the field run: "quick" (5 final / 7 pool) or
    # "standard" (8 / 12). Resolved once before the graph runs (request > env
    # default) and carried in state so rank, selection, extraction, and mapping
    # all size themselves off the same choice.
    profile: str
    exact_match_paper_id: str | None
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
    # Resolved corpus description, built once by select. Read by the landscape
    # stage so the prompt, the claim validator, and the renderer all describe
    # the same sample instead of each inferring it from the topic string. None
    # until select runs.
    corpus_context: CorpusContext | None
    errors: list[str]
    run_metadata: dict[str, Any]


def initial_state(
    topic: str,
    run_id: str | None = None,
    run_mode: str = "field",
    profile: str | None = None,
) -> ResearchWorkflowState:
    return {
        "topic": topic,
        "run_id": run_id,
        "run_mode": run_mode,
        "profile": profile or settings.CORPUS_PROFILE,
        "exact_match_paper_id": None,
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
        "corpus_context": None,
        "errors": [],
        "run_metadata": {},
    }
