from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class PaperRole(str, Enum):
    FOUNDATIONAL = "foundational"
    CORE_METHOD = "core_method"
    MAJOR_IMPROVEMENT = "major_improvement"
    SURVEY = "survey"
    EVALUATION = "evaluation"
    APPLICATION = "application"
    RECENT_DIRECTION = "recent_direction"


class PaperMetadata(BaseModel):
    model_config = {"from_attributes": True}

    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    published_date: str | None = None
    updated_date: str | None = None
    categories: list[str] = Field(default_factory=list)
    arxiv_url: str | None = None
    pdf_url: str | None = None
    citation_count: int | None = None
    is_canonical: bool = False
    bm25_score: float | None = None
    semantic_score: float | None = None
    combined_score: float | None = None
    llm_relevance: float | None = None
    llm_role: PaperRole | None = None
    llm_reason: str | None = None
    fetched_at: datetime | None = None


class Evidence(BaseModel):
    claim: str
    source_paper_id: str | None = None
    page: int | None = None
    section: str | None = None
    paragraph_id: str | None = None


class PaperInsight(BaseModel):
    paper_id: str
    title: str
    year: int | None = None
    problem: str = ""
    research_question: str = ""
    key_idea: str = ""
    method: str = ""
    architecture: str = ""
    datasets: list[str] = Field(default_factory=list)
    baselines: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    results: list[str] = Field(default_factory=list)
    main_contribution: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    research_area: list[str] = Field(default_factory=list)
    related_concepts: list[str] = Field(default_factory=list)
    paper_role: PaperRole | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    is_metadata_only: bool = False


class ResearchTheme(BaseModel):
    theme: str
    description: str = ""
    papers: list[str] = Field(default_factory=list)
    concepts: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)


class Relationship(BaseModel):
    source: str
    relation: str
    target: str
    confidence: float = 0.0
    evidence: list[Evidence] = Field(default_factory=list)


class ReadingStep(BaseModel):
    paper_id: str
    title: str
    reason_to_read: str = ""
    prerequisite: list[str] = Field(default_factory=list)
    what_to_learn: str = ""


class ResearchState(BaseModel):
    topic: str = ""
    expanded_queries: list[str] = Field(default_factory=list)
    candidate_papers: list[PaperMetadata] = Field(default_factory=list)
    ranked_papers: list[PaperMetadata] = Field(default_factory=list)
    selected_papers: list[PaperMetadata] = Field(default_factory=list)
    documents: list[dict] = Field(default_factory=list)
    paper_insights: list[PaperInsight] = Field(default_factory=list)
    themes: list[ResearchTheme] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    timeline: list[dict] = Field(default_factory=list)
    reading_path: list[ReadingStep] = Field(default_factory=list)
    research_landscape: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    run_id: str | None = None
    run_metadata: dict[str, Any] = Field(default_factory=dict)
