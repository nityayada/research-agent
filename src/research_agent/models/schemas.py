from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

# Explicit sentinel for honestly-absent information. The pipeline must emit
# this instead of inventing content — and must never render it as a blank or
# a fake conclusion.
NOT_REPORTED = "Not explicitly reported in the paper."


class PaperRole(str, Enum):
    FOUNDATIONAL = "foundational"
    CORE_METHOD = "core_method"
    MAJOR_IMPROVEMENT = "major_improvement"
    SURVEY = "survey"
    EVALUATION = "evaluation"
    APPLICATION = "application"
    RECENT_DIRECTION = "recent_direction"


class PaperAnalysisStatus(str, Enum):
    """Per-paper lifecycle: discovery -> selection -> extraction -> analysis."""

    DISCOVERED = "discovered"
    SELECTED = "selected"
    PDF_EXTRACTED = "pdf_extracted"
    ANALYSIS_PENDING = "analysis_pending"
    ANALYZING = "analyzing"
    ANALYSIS_COMPLETE = "analysis_complete"
    ANALYSIS_FAILED = "analysis_failed"


class RunStatus(str, Enum):
    """Overall run truth (reported in run_metadata, never implied by `completed`)."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"


class FailureCategory(str, Enum):
    """Shared LLM-failure taxonomy (router, storage, API, UI all use this)."""

    QUOTA_EXHAUSTED = "quota_exhausted"
    RATE_LIMITED = "rate_limited"
    TIMEOUT = "timeout"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    INVALID_RESPONSE = "invalid_response"
    MALFORMED_JSON = "malformed_json"
    CONTEXT_LENGTH = "context_length"
    AUTH_OR_CONFIG = "auth_or_config"
    RETIRED_MODEL = "retired_model"
    UNKNOWN = "unknown"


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
    # Traceability into the stored extraction: which chunk the claim came from
    # and the verbatim source span. An item whose quote does not verify
    # verbatim against the supplied text is dropped, never stored.
    chunk_id: str | None = None
    quote: str | None = None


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
    # --- analysis state & provenance (honest status, never implied) ---
    status: PaperAnalysisStatus = PaperAnalysisStatus.ANALYSIS_COMPLETE
    source_scope: Literal["full_text", "abstract_only"] = "full_text"
    model: str | None = None
    provider: str | None = None
    analyzed_at: str | None = None
    schema_version: str | None = None
    prompt_version: str | None = None
    analysis_error: str | None = None
    analysis_fail_category: str | None = None
    # Evidence grouped by the insight field it supports ("method",
    # "results", ...); derived from each item's field tag. The flat
    # `evidence` list is kept for backward compatibility.
    field_evidence: dict[str, list[Evidence]] = Field(default_factory=dict)
    # What they measured and what it showed, in prose (the flat
    # datasets/baselines/metrics lists are the itemized counterpart).
    evaluation_summary: str = ""
    # Labelled abstract-derived fallback shown only when full-text analysis
    # failed. Excluded from completeness math and theme input by contract.
    abstract_only_summary: str = ""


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
