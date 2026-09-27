"""Persistent store for extracted papers, chunks, analyses, and LLM calls.

Single source of truth for everything the pipeline produces after PDF
download: the extracted full text (so LLM retries never re-download),
page-attributed chunks (the unit of analysis), per-paper analysis state and
provenance (model, versions, failure category), and an LLM call log for
observability. All writes are best-effort from the pipeline's perspective —
a store failure must never fail a run.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from research_agent.config.settings import settings

_log = logging.getLogger(__name__)

Base = declarative_base()

# Version of the analysis schema/prompt that produced a stored insight. A
# retry reuses a stored analysis only when both match the current code, so
# bumping either forces re-analysis from the stored text (no re-download).
ANALYSIS_SCHEMA_VERSION = "1"
ANALYSIS_PROMPT_VERSION = "1"


class RunModel(Base):
    __tablename__ = "runs"
    run_id = Column(String, primary_key=True)
    topic = Column(String, nullable=False)
    expanded_queries = Column(Text, default="[]")
    candidate_count = Column(Integer, default=0)
    deduplicated_count = Column(Integer, default=0)
    ranked_count = Column(Integer, default=0)
    selected_count = Column(Integer, default=0)
    processing_time_seconds = Column(Float, default=0.0)
    failed_papers = Column(Text, default="[]")
    llm_calls = Column(Integer, default=0)
    errors = Column(Text, default="[]")
    created_at = Column(DateTime, default=datetime.utcnow)


class PaperModel(Base):
    __tablename__ = "papers"
    id = Column(Integer, primary_key=True, autoincrement=True)
    paper_id = Column(String, unique=True, nullable=False, index=True)
    title = Column(Text, nullable=False)
    authors = Column(Text, default="[]")
    abstract = Column(Text, default="")
    published_date = Column(String, nullable=True)
    categories = Column(Text, default="[]")
    arxiv_url = Column(Text, nullable=True)
    pdf_url = Column(Text, nullable=True)
    bm25_score = Column(Float)
    semantic_score = Column(Float)
    combined_score = Column(Float)
    llm_relevance = Column(Float)
    llm_role = Column(String)
    llm_reason = Column(Text)
    fetched_at = Column(DateTime, default=datetime.utcnow)
    # --- extraction provenance (the reusable source of truth) ---
    full_text = Column(Text, default="")
    page_texts_json = Column(Text, default="[]")
    sections_json = Column(Text, default="[]")
    page_count = Column(Integer, default=0)
    ocr_used = Column(Boolean, default=False)
    content_hash = Column(String, nullable=True)  # sha256 of the source PDF
    extractor_version = Column(String, nullable=True)
    extracted_at = Column(String, nullable=True)  # ISO timestamp
    extraction_status = Column(String, default="extracted")
    # --- analysis state (one row per paper, updated in place) ---
    analysis_status = Column(String, default="analysis_pending")
    analysis_fail_category = Column(String, nullable=True)
    analysis_error = Column(String, nullable=True)
    analysis_model = Column(String, nullable=True)
    analysis_provider = Column(String, nullable=True)
    analyzed_at = Column(String, nullable=True)  # ISO timestamp
    analysis_schema_version = Column(String, nullable=True)
    analysis_prompt_version = Column(String, nullable=True)
    retry_count = Column(Integer, default=0)


class PaperChunkModel(Base):
    __tablename__ = "paper_chunks"
    __table_args__ = (UniqueConstraint("paper_id", "chunk_id", name="uq_paper_chunk"),)
    id = Column(Integer, primary_key=True, autoincrement=True)
    paper_id = Column(String, nullable=False, index=True)
    chunk_id = Column(String, nullable=False)
    page = Column(Integer, default=1)
    section = Column(String, default="preamble")
    chunk_order = Column(Integer, default=0)
    char_start = Column(Integer, nullable=True)
    char_end = Column(Integer, nullable=True)
    text = Column(Text, default="")


class PaperInsightModel(Base):
    __tablename__ = "paper_insights"
    id = Column(Integer, primary_key=True, autoincrement=True)
    paper_id = Column(String, nullable=False, index=True)
    title = Column(Text, nullable=False)
    year = Column(Integer)
    problem = Column(Text, default="")
    research_question = Column(Text, default="")
    key_idea = Column(Text, default="")
    method = Column(Text, default="")
    architecture = Column(Text, default="")
    datasets = Column(Text, default="[]")
    baselines = Column(Text, default="[]")
    metrics = Column(Text, default="[]")
    results = Column(Text, default="[]")
    main_contribution = Column(Text, default="[]")
    limitations = Column(Text, default="[]")
    assumptions = Column(Text, default="[]")
    research_area = Column(Text, default="[]")
    related_concepts = Column(Text, default="[]")
    paper_role = Column(String)
    evidence = Column(Text, default="[]")
    # --- analysis provenance ---
    status = Column(String, default="analysis_complete")
    source_scope = Column(String, default="full_text")
    model = Column(String, nullable=True)
    provider = Column(String, nullable=True)
    analyzed_at = Column(String, nullable=True)  # ISO timestamp
    schema_version = Column(String, nullable=True)
    prompt_version = Column(String, nullable=True)


class LLMCallLogModel(Base):
    __tablename__ = "llm_call_log"
    id = Column(Integer, primary_key=True, autoincrement=True)
    paper_id = Column(String, nullable=True, index=True)
    stage = Column(String, nullable=False)
    provider = Column(String, nullable=True)
    model = Column(String, nullable=True)
    status = Column(String, nullable=False)  # success | failed | degraded_skip
    failure_category = Column(String, nullable=True)
    attempts = Column(Integer, default=1)
    latency_ms = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


def get_engine():
    url = settings.DATABASE_URL
    if url.startswith("sqlite+aiosqlite://"):
        # This module uses the *sync* ORM: rewrite async-driver URLs to the
        # sync driver instead of crashing on connect.
        url = "sqlite://" + url.split("://", 1)[1]
    return create_engine(url, echo=False, future=True)


def get_session():
    engine = get_engine()
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()


@contextmanager
def session_scope():
    """Transactional session; rolls back (never raises past the caller)."""
    session = get_session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db() -> None:
    engine = get_engine()
    Base.metadata.create_all(bind=engine)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def save_extraction(
    session,
    paper_id: str,
    title: str,
    parsed: dict,
    chunks: list[dict],
    extractor_version: str,
) -> None:
    """Upsert a paper's extracted text + chunks (replaces old chunks)."""
    row = session.query(PaperModel).filter_by(paper_id=paper_id).one_or_none()
    if row is None:
        row = PaperModel(paper_id=paper_id, title=title)
        session.add(row)
    row.title = title
    row.full_text = parsed.get("text", "") or ""
    row.page_texts_json = json.dumps(parsed.get("page_texts", []) or [])
    row.sections_json = json.dumps(parsed.get("sections", []) or [])
    row.page_count = parsed.get("page_count", 0) or 0
    row.ocr_used = bool(parsed.get("ocr_used", False))
    row.content_hash = parsed.get("pdf_sha256")
    row.extractor_version = extractor_version
    row.extracted_at = parsed.get("extracted_at") or _now_iso()
    row.extraction_status = "extracted"
    session.query(PaperChunkModel).filter_by(paper_id=paper_id).delete()
    for order, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            continue
        session.add(
            PaperChunkModel(
                paper_id=paper_id,
                chunk_id=chunk.get("chunk_id") or f"{paper_id}:chunk:{order}",
                page=chunk.get("page", 1) or 1,
                section=chunk.get("section") or "preamble",
                chunk_order=chunk.get("order", order),
                char_start=chunk.get("char_start"),
                char_end=chunk.get("char_end"),
                text=chunk.get("text", "") or "",
            )
        )
    session.flush()


def load_extraction(session, paper_id: str, extractor_version: str) -> dict | None:
    """Return the stored extraction shaped like process_paper() output, or
    None when absent/stale (version mismatch forces a re-parse, never reuse
    of records produced by an older parser generation)."""
    row = session.query(PaperModel).filter_by(paper_id=paper_id).one_or_none()
    if row is None or not (row.full_text or ""):
        return None
    if row.extractor_version != extractor_version:
        return None
    try:
        page_texts = json.loads(row.page_texts_json or "[]")
        sections = json.loads(row.sections_json or "[]")
    except ValueError:
        return None
    chunk_rows = (
        session.query(PaperChunkModel)
        .filter_by(paper_id=paper_id)
        .order_by(PaperChunkModel.chunk_order)
        .all()
    )
    return {
        "text": row.full_text,
        "page_texts": page_texts,
        "sections": sections,
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "paper_id": paper_id,
                "text": c.text,
                "page": c.page,
                "section": c.section,
                "order": c.chunk_order,
                "char_start": c.char_start,
                "char_end": c.char_end,
            }
            for c in chunk_rows
        ],
        "page_count": row.page_count or 0,
        "ocr_used": bool(row.ocr_used),
        "pdf_sha256": row.content_hash,
        "extractor_version": row.extractor_version,
        "extracted_at": row.extracted_at,
    }


def import_parsed_json(
    session, paper_id: str, title: str, record: dict, extractor_version: str
) -> bool:
    """Migrate a data/parsed/*.json record into the store (one-way import).

    Lets existing cached parses survive the move to SQLite without a
    re-download; chunks are (re)computed from the stored text. Returns False
    when the record is unusable (caller falls through to a fresh download).
    """
    from research_agent.extraction.chunker import chunk_document

    if not isinstance(record, dict) or not (record.get("text") or ""):
        return False
    chunks = chunk_document(record, paper_id)
    save_extraction(session, paper_id, title, record, chunks, extractor_version)
    return True


def save_analysis(session, insight) -> None:
    """Persist a validated (or failed-status) PaperInsight and roll its state
    into the parent paper row. ``insight`` is a PaperInsight pydantic model;
    failed records persist too — that is how retries know what to redo."""
    from research_agent.models.schemas import PaperAnalysisStatus

    row = session.query(PaperInsightModel).filter_by(paper_id=insight.paper_id).one_or_none()
    if row is None:
        row = PaperInsightModel(paper_id=insight.paper_id, title=insight.title)
        session.add(row)
    row.title = insight.title
    row.year = insight.year
    row.problem = insight.problem or ""
    row.research_question = insight.research_question or ""
    row.key_idea = insight.key_idea or ""
    row.method = insight.method or ""
    row.architecture = insight.architecture or ""
    row.datasets = json.dumps(list(insight.datasets or []))
    row.baselines = json.dumps(list(insight.baselines or []))
    row.metrics = json.dumps(list(insight.metrics or []))
    row.results = json.dumps(list(insight.results or []))
    row.main_contribution = json.dumps(list(insight.main_contribution or []))
    row.limitations = json.dumps(list(insight.limitations or []))
    row.assumptions = json.dumps(list(insight.assumptions or []))
    row.research_area = json.dumps(list(insight.research_area or []))
    row.related_concepts = json.dumps(list(insight.related_concepts or []))
    row.paper_role = insight.paper_role.value if insight.paper_role else None
    row.evidence = json.dumps([e.model_dump(mode="json") for e in (insight.evidence or [])])
    status = insight.status
    if isinstance(status, PaperAnalysisStatus):
        row.status = status.value
    else:
        row.status = str(status or PaperAnalysisStatus.ANALYSIS_FAILED.value)
    row.source_scope = insight.source_scope or "full_text"
    row.model = insight.model
    row.provider = insight.provider
    row.analyzed_at = insight.analyzed_at or _now_iso()
    row.schema_version = insight.schema_version or ANALYSIS_SCHEMA_VERSION
    row.prompt_version = insight.prompt_version or ANALYSIS_PROMPT_VERSION
    session.flush()

    paper = session.query(PaperModel).filter_by(paper_id=insight.paper_id).one_or_none()
    if paper is None:
        paper = PaperModel(paper_id=insight.paper_id, title=insight.title)
        session.add(paper)
    paper.analysis_status = row.status
    paper.analysis_fail_category = insight.analysis_fail_category
    paper.analysis_error = (insight.analysis_error or "")[:500] if insight.analysis_error else None
    paper.analysis_model = insight.model
    paper.analysis_provider = insight.provider
    paper.analyzed_at = row.analyzed_at
    paper.analysis_schema_version = row.schema_version
    paper.analysis_prompt_version = row.prompt_version
    paper.retry_count = (paper.retry_count or 0) + 1
    session.flush()


def log_llm_call(
    session,
    stage: str,
    status: str,
    paper_id: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    failure_category: str | None = None,
    attempts: int = 1,
    latency_ms: int | None = None,
) -> None:
    """Append one LLM-call observability row (paper, stage, model, outcome)."""
    session.add(
        LLMCallLogModel(
            paper_id=paper_id,
            stage=stage,
            provider=provider,
            model=model,
            status=status,
            failure_category=failure_category,
            attempts=attempts,
            latency_ms=latency_ms,
        )
    )
    session.flush()
