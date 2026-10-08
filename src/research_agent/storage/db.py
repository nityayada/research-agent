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
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from hashlib import sha256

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

# The run currently in flight, so an LLM call logged deep inside the router can
# be attributed to it without threading a run id through every call site.
#
# A contextvar rather than a plain global because the pipeline is concurrent:
# several papers extract in parallel via asyncio.to_thread, and only a copied
# context guarantees a call is labelled with the run that actually caused it.
# It lives here, not in workflows/, because this module must stay importable
# from the router without pulling the workflow graph in behind it.
_CURRENT_RUN_ID: ContextVar[str | None] = ContextVar("research_agent_run_id", default=None)


def set_current_run_id(run_id: str | None):
    """Bind LLM-call logging to a run. Returns the token for reset_current_run_id."""
    return _CURRENT_RUN_ID.set(run_id)


def reset_current_run_id(token) -> None:
    _CURRENT_RUN_ID.reset(token)


def current_run_id() -> str | None:
    return _CURRENT_RUN_ID.get()

# Version of the analysis schema/prompt that produced a stored insight. A
# retry reuses a stored analysis only when both match the current code, so
# bumping either forces re-analysis from the stored text (no re-download).
# "2" added structured architecture_components extraction for every insight.
# "3" added the architecture graph (nodes + directed edges) and component
# chunk_id provenance, and started feeding stored figure OCR text to the
# extraction prompt.
ANALYSIS_SCHEMA_VERSION = "3"
ANALYSIS_PROMPT_VERSION = "3"


class RunModel(Base):
    """One research run, from topic to finished landscape.

    Written once per run at the end of the workflow (``record_run_node``), so a
    missing row is itself a signal: the run died before it could report. The
    per-stage detail lives in the other tables — this is the run-level summary
    that makes a failed run diagnosable after the process exits, since the API's
    ``jobs`` dict is in-memory only.
    """

    __tablename__ = "runs"
    run_id = Column(String, primary_key=True)
    topic = Column(String, nullable=False)
    # "paper" = the query named one paper exactly, "field" = a multi-paper
    # landscape. Persisted because the two produce incomparable result sets and
    # a mixed history is impossible to read.
    run_mode = Column(String, nullable=True)
    # "complete" | "degraded" | "no_relevant_papers" | "failed". Without this a
    # stored run cannot be told apart from one that is still running.
    status = Column(String, nullable=True)
    expanded_queries = Column(Text, default="[]")
    # What was actually sent to arXiv, which is what makes "found nothing"
    # debuggable: the topic may be fine and the expansion wrong.
    searched_queries = Column(Text, default="[]")
    # Pre-dedup candidate count, kept beside the post-dedup one so the
    # dedup's effectiveness is measurable instead of invisible.
    raw_candidate_count = Column(Integer, default=0)
    candidate_count = Column(Integer, default=0)
    deduplicated_count = Column(Integer, default=0)
    ranked_count = Column(Integer, default=0)
    selected_count = Column(Integer, default=0)
    corpus_size = Column(Integer, nullable=True)
    corpus_tier = Column(String, nullable=True)
    processing_time_seconds = Column(Float, default=0.0)
    failed_papers = Column(Text, default="[]")
    llm_calls = Column(Integer, default=0)
    # Why a run produced nothing, e.g. "no_relevant_papers". Distinct from
    # `errors`: this is the single reason the *result* is empty.
    failure_reason = Column(String, nullable=True)
    errors = Column(Text, default="[]")
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)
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
    selection_reason_json = Column(Text, nullable=True)
    selection_signals_json = Column(Text, nullable=True)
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


class PaperFigureModel(Base):
    """One detected figure with its caption and OCR'd text.

    Figures are the only evidence source that lives outside the PDF text
    layer: a diagram's block labels ("Add & Norm", "Positional Encoding") are
    drawn as pixels, so ``page_texts`` cannot verify them. Persisting the OCR
    text separately is what lets the evidence harness accept a figure-derived
    quote as *supported by the figure* instead of mislabelling it fabricated.

    ``image_path`` is reserved for a future renderer and stays NULL in v1 — the
    pipeline never keeps figure pixels, and the API must not ship them.
    """

    __tablename__ = "paper_figures"
    __table_args__ = (UniqueConstraint("paper_id", "figure_key", name="uq_paper_figure"),)
    id = Column(Integer, primary_key=True, autoincrement=True)
    paper_id = Column(String, nullable=False, index=True)
    # Stable within a paper ("figure_1", or "p3:vector:0" when the figure is
    # never captioned) so a node can cite the exact record it came from.
    figure_key = Column(String, nullable=False)
    figure_number = Column(Integer, nullable=True)
    page = Column(Integer, default=1)
    caption = Column(Text, default="")
    # "raster" | "vector"
    source_kind = Column(String, default="raster")
    bbox_json = Column(Text, default="[]")
    # Text lifted straight out of the PDF text layer inside the figure region
    # (vector diagrams) — verbatim and therefore text-verifiable.
    text_text = Column(Text, default="")
    # Tesseract output for raster regions only. Never treated as proof of
    # topology: it is a bag of labels with no arrows.
    ocr_text = Column(Text, default="")
    ocr_engine = Column(String, nullable=True)
    # Labels read off the rendered crop by a vision model, for figures whose
    # labels exist only as pixels. Verified by the same path as OCR, so it can
    # support a component but never an edge.
    vision_text = Column(Text, default="")
    vision_status = Column(String, default="skipped")
    vision_model = Column(String, nullable=True)
    vision_error = Column(Text, nullable=True)
    # "ok" | "skipped" | "failed"
    ocr_status = Column(String, default="skipped")
    ocr_error = Column(Text, nullable=True)
    image_path = Column(String, nullable=True)
    content_hash = Column(String, nullable=True)
    extractor_version = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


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
    architecture_components = Column(Text, default="[]")
    # Structured node/edge graph. Stored separately from the prose "architecture"
    # string so the frontend can draw real connections instead of guessing an
    # arrow order out of a sentence.
    architecture_graph = Column(Text, default="")
    datasets = Column(Text, default="[]")
    baselines = Column(Text, default="[]")
    metrics = Column(Text, default="[]")
    results = Column(Text, default="[]")
    main_contribution = Column(Text, default="[]")
    limitations = Column(Text, default="[]")
    assumptions = Column(Text, default="[]")
    # Author-stated future work. Empty list = the paper states none.
    future_work = Column(Text, default="[]")
    research_area = Column(Text, default="[]")
    related_concepts = Column(Text, default="[]")
    paper_role = Column(String)
    evidence = Column(Text, default="[]")
    why_selected = Column(Text, nullable=True)
    selection_reason_json = Column(Text, nullable=True)
    selection_signals_json = Column(Text, nullable=True)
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
    # The run that triggered this call. Nullable because a call can be made
    # outside any run (the /health probe, the exact-title probe), and indexed
    # because "what did this run spend" is the question the runs table answers.
    run_id = Column(String, nullable=True, index=True)
    paper_id = Column(String, nullable=True, index=True)
    stage = Column(String, nullable=False)
    provider = Column(String, nullable=True)
    model = Column(String, nullable=True)
    status = Column(String, nullable=False)  # success | failed | degraded_skip
    failure_category = Column(String, nullable=True)
    attempts = Column(Integer, default=1)
    latency_ms = Column(Integer, nullable=True)
    input_chars = Column(Integer, nullable=True)
    output_chars = Column(Integer, nullable=True)
    # ms this call actually waited in the token bucket (0 when not paced).
    # Lets /llm-calls answer "which call blocked the run longest".
    bucket_wait_ms = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class LLMResultCacheModel(Base):
    """DB-backed cache of LLM results (analyses + cheap classification).

    One row per (task, paper, content hash, prompt, schema, model, provider)
    key so a repeat run reuses a stored result ONLY when every factor matches
    — bumping a prompt/schema version or switching providers/models forces a
    fresh call. The DB is the single source of truth: no second cache store.
    """

    __tablename__ = "llm_result_cache"
    cache_key = Column(String, primary_key=True)
    task = Column(String, nullable=False)
    paper_id = Column(String, nullable=True, index=True)
    result_json = Column(Text, nullable=False)
    model = Column(String, nullable=True)
    provider = Column(String, nullable=True)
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
    _migrate_additive_columns(engine)
    _ensure_indexes(engine)


# Indexes that matter for reads the pipeline actually makes. create_all builds
# these on a fresh database (they are declared with index=True), but a database
# that predates a column keeps whatever it had: ALTER TABLE ADD COLUMN cannot
# attach an index, so a migrated llm_call_log would keep run_id unindexed and
# turn every "what did this run spend" count into a full table scan.
_INDEXES: tuple[tuple[str, str], ...] = (
    ("ix_llm_call_log_run_id", "llm_call_log(run_id)"),
)


def _ensure_indexes(engine) -> None:
    """Create any declared index a migrated table is missing. Best-effort."""
    try:
        from sqlalchemy import inspect

        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        with engine.begin() as conn:
            for name, target in _INDEXES:
                table = target.split("(")[0]
                if table not in tables:
                    continue
                conn.exec_driver_sql(f"CREATE INDEX IF NOT EXISTS {name} ON {target}")
    except Exception as exc:  # noqa: BLE001
        _log.warning("index migration skipped: %s", exc)


def _migrate_additive_columns(engine) -> None:
    """Apply additive column changes to pre-existing SQLite databases.

    ``create_all`` only creates missing tables — it never ALTERs an existing
    one, so columns added after a table shipped (e.g. input/output sizes on
    llm_call_log, architecture_components on paper_insights) must be added
    explicitly or every row insert silently fails. Best-effort: a migration
    hiccup must not stop startup.
    """
    additions: dict[str, dict[str, str]] = {
        "llm_call_log": {
            "input_chars": "INTEGER",
            "output_chars": "INTEGER",
            "run_id": "TEXT",
            "bucket_wait_ms": "INTEGER",
        },
        "runs": {
            "run_mode": "TEXT",
            "status": "TEXT",
            "searched_queries": "TEXT",
            "raw_candidate_count": "INTEGER",
            "corpus_size": "INTEGER",
            "corpus_tier": "TEXT",
            "failure_reason": "TEXT",
            "started_at": "DATETIME",
            "finished_at": "DATETIME",
        },
        "papers": {
            "selection_reason_json": "TEXT",
            "selection_signals_json": "TEXT",
        },
        "paper_insights": {
            "why_selected": "TEXT",
            "selection_reason_json": "TEXT",
            "selection_signals_json": "TEXT",
            "architecture_components": "TEXT",
            "architecture_graph": "TEXT",
            "future_work": "TEXT",
        },
        "paper_figures": {
            "vision_text": "TEXT",
            "vision_status": "TEXT",
            "vision_model": "TEXT",
            "vision_error": "TEXT",
        },
    }
    try:
        from sqlalchemy import inspect

        inspector = inspect(engine)
        for table, columns in additions.items():
            if table not in inspector.get_table_names():
                continue
            existing = {c["name"] for c in inspector.get_columns(table)}
            missing = {name: ddl for name, ddl in columns.items() if name not in existing}
            if not missing:
                continue
            with engine.begin() as conn:
                for name, ddl in missing.items():
                    conn.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
            _log.info("%s migration added columns: %s", table, ", ".join(missing))
    except Exception as exc:  # noqa: BLE001
        _log.warning("additive migration skipped: %s", exc)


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
    # Figures are a separate table: they carry evidence that page_texts cannot
    # verify, so they must be loadable on their own. Always written, even when
    # the list is empty — a re-parse that finds no figures must clear the rows a
    # previous parse stored, or stale OCR text would keep vouching for claims.
    save_figures(
        session, paper_id, parsed.get("figures") or [], extractor_version, content_hash=row.content_hash
    )
    session.flush()


def save_figures(
    session,
    paper_id: str,
    figures: list[dict],
    extractor_version: str,
    content_hash: str | None = None,
) -> None:
    """Replace a paper's stored figures.

    Figure data is additive to the extraction: a paper with zero detected
    figures stores zero rows, and a caller that never found figures simply
    doesn't call this. Replacing wholesale keeps a re-parse from leaving stale
    figure rows behind.
    """
    session.query(PaperFigureModel).filter_by(paper_id=paper_id).delete()
    for index, figure in enumerate(figures or []):
        if not isinstance(figure, dict):
            continue
        figure_key = str(figure.get("figure_key") or f"p{figure.get('page', 1) or 1}:{index}")
        bbox = figure.get("bbox")
        try:
            bbox_json = json.dumps([round(float(v), 2) for v in bbox]) if bbox else "[]"
        except (TypeError, ValueError):
            bbox_json = "[]"
        session.add(
            PaperFigureModel(
                paper_id=paper_id,
                figure_key=figure_key,
                figure_number=_coerce_int(figure.get("figure_number")),
                page=_coerce_int(figure.get("page")) or 1,
                caption=str(figure.get("caption") or ""),
                source_kind=str(figure.get("source_kind") or "raster"),
                bbox_json=bbox_json,
                text_text=str(figure.get("text_text") or ""),
                ocr_text=str(figure.get("ocr_text") or ""),
                ocr_engine=figure.get("ocr_engine"),
                ocr_status=str(figure.get("ocr_status") or "skipped"),
                ocr_error=(str(figure["ocr_error"])[:500] if figure.get("ocr_error") else None),
                vision_text=str(figure.get("vision_text") or ""),
                vision_status=str(figure.get("vision_status") or "skipped"),
                vision_model=figure.get("vision_model"),
                vision_error=(
                    str(figure["vision_error"])[:500] if figure.get("vision_error") else None
                ),
                image_path=figure.get("image_path"),
                # Every figure is tied to the paper content that produced it, so
                # a figure can never outlive the PDF version it was read from.
                content_hash=figure.get("content_hash") or content_hash,
                extractor_version=extractor_version,
            )
        )
    session.flush()


def _coerce_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def load_figures(session, paper_id: str) -> list[dict]:
    """Return a paper's stored figures in document order.

    Unlike the extraction loader this never returns None — "no figures" is an
    honest empty list, and callers (extraction context, evidence harness) must
    keep working on a text-only paper.
    """
    rows = (
        session.query(PaperFigureModel)
        .filter_by(paper_id=paper_id)
        .order_by(PaperFigureModel.page, PaperFigureModel.id)
        .all()
    )
    figures: list[dict] = []
    for row in rows:
        try:
            bbox = json.loads(row.bbox_json or "[]")
        except ValueError:
            bbox = []
        figures.append(
            {
                "figure_key": row.figure_key,
                "figure_number": row.figure_number,
                "page": row.page,
                "caption": row.caption or "",
                "source_kind": row.source_kind or "raster",
                "bbox": bbox if isinstance(bbox, list) else [],
                "text_text": row.text_text or "",
                "ocr_text": row.ocr_text or "",
                "ocr_engine": row.ocr_engine,
                "ocr_status": row.ocr_status or "skipped",
                "ocr_error": row.ocr_error,
                "vision_text": row.vision_text or "",
                "vision_status": row.vision_status or "skipped",
                "vision_model": row.vision_model,
                # Carried so a caller can tell which PDF version a figure came
                # from and which parser produced it. Deliberately no image bytes:
                # a stored figure is text, and image_path stays nullable.
                "image_path": row.image_path,
                "content_hash": row.content_hash,
                "extractor_version": row.extractor_version,
            }
        )
    return figures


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
        "figures": load_figures(session, paper_id),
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


def get_paper_chunks(session, paper_id: str) -> list[dict]:
    """The stored chunks of one paper, ordered, as plain dicts.

    A read-only view for retrieval (research chat). It deliberately does not
    pull the full extraction off the ``papers`` row (full text + figures +
    JSON blobs): chat only needs the chunk text + attribution, so it pays for
    exactly that. Reuses the same ordering as ``load_extraction`` so the two
    views never disagree about chunk order.
    """
    rows = (
        session.query(PaperChunkModel)
        .filter_by(paper_id=paper_id)
        .order_by(PaperChunkModel.chunk_order)
        .all()
    )
    return [
        {
            "chunk_id": c.chunk_id,
            "paper_id": c.paper_id,
            "text": c.text,
            "page": c.page,
            "section": c.section,
            "order": c.chunk_order,
            "char_start": c.char_start,
            "char_end": c.char_end,
        }
        for c in rows
    ]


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


def save_analysis(session, insight, *, attempt: bool = True) -> None:
    """Persist a validated (or failed-status) PaperInsight and roll its state
    into the parent paper row. ``insight`` is a PaperInsight pydantic model;
    failed records persist too — that is how retries know what to redo.

    ``attempt=False`` marks an amendment of an already-counted analysis (e.g.
    selection metadata annotated after extraction) so retry_count keeps
    counting real analysis attempts instead of storage writes.
    """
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
    row.architecture_components = json.dumps(
        [c.model_dump(mode="json") for c in (insight.architecture_components or [])]
    )
    # A graph is optional: "no graph for this paper" is an honest state, stored
    # as NULL rather than a graph of zero nodes. model_dump(mode="json") is
    # required — the raw pydantic model is not JSON-serializable.
    row.architecture_graph = (
        json.dumps(insight.architecture_graph.model_dump(mode="json"))
        if insight.architecture_graph is not None
        else None
    )
    row.datasets = json.dumps(list(insight.datasets or []))
    row.baselines = json.dumps(list(insight.baselines or []))
    row.metrics = json.dumps(list(insight.metrics or []))
    row.results = json.dumps(list(insight.results or []))
    row.main_contribution = json.dumps(list(insight.main_contribution or []))
    row.limitations = json.dumps(list(insight.limitations or []))
    row.future_work = json.dumps(list(insight.future_work or []))
    row.assumptions = json.dumps(list(insight.assumptions or []))
    row.research_area = json.dumps(list(insight.research_area or []))
    row.related_concepts = json.dumps(list(insight.related_concepts or []))
    row.paper_role = insight.paper_role.value if insight.paper_role else None
    row.evidence = json.dumps([e.model_dump(mode="json") for e in (insight.evidence or [])])
    row.why_selected = insight.why_selected
    row.selection_reason_json = (
        json.dumps(insight.selection_reason.model_dump(mode="json"))
        if insight.selection_reason is not None
        else None
    )
    row.selection_signals_json = (
        json.dumps(insight.selection_signals.model_dump(mode="json"))
        if insight.selection_signals is not None
        else None
    )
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
    if attempt:
        paper.retry_count = (paper.retry_count or 0) + 1
    paper.selection_reason_json = row.selection_reason_json
    paper.selection_signals_json = row.selection_signals_json
    session.flush()


def _load_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except ValueError:
        return []
    return [str(item) for item in value] if isinstance(value, list) else []


def load_analysis(session, paper_id: str):
    """Reconstruct a stored PaperInsight from its row, or None.

    Records written by older code generations (missing newer columns) load
    with honest defaults — e.g. no architecture_components — never an error.
    """
    from research_agent.models.schemas import (
        ArchitectureComponent,
        ArchitectureGraph,
        Evidence,
        PaperAnalysisStatus,
        PaperInsight,
        PaperRole,
        SelectionReason,
        SelectionSignals,
    )

    row = session.query(PaperInsightModel).filter_by(paper_id=paper_id).one_or_none()
    if row is None:
        return None
    paper_role = None
    if row.paper_role:
        try:
            paper_role = PaperRole(row.paper_role)
        except ValueError:
            paper_role = None
    status = PaperAnalysisStatus.ANALYSIS_COMPLETE
    if row.status:
        try:
            status = PaperAnalysisStatus(row.status)
        except ValueError:
            status = PaperAnalysisStatus.ANALYSIS_COMPLETE
    evidence: list[Evidence] = []
    components: list[ArchitectureComponent] = []
    if row.evidence:
        try:
            evidence = [
                Evidence(**entry)
                for entry in json.loads(row.evidence)
                if isinstance(entry, dict)
            ]
        except (ValueError, TypeError):
            evidence = []
    if row.architecture_components:
        try:
            components = [
                ArchitectureComponent(**entry)
                for entry in json.loads(row.architecture_components)
                if isinstance(entry, dict)
            ]
        except (ValueError, TypeError):
            components = []
    graph: ArchitectureGraph | None = None
    if row.architecture_graph:
        try:
            parsed_graph = json.loads(row.architecture_graph)
        except (ValueError, TypeError):
            parsed_graph = None
        if isinstance(parsed_graph, dict):
            try:
                graph = ArchitectureGraph.model_validate(parsed_graph)
            except Exception:  # noqa: BLE001
                # A stored graph that no longer validates is dropped, never
                # partially trusted — the frontend must not draw edges whose
                # endpoints it cannot resolve.
                graph = None
    selection_reason = None
    if row.selection_reason_json:
        try:
            selection_reason = SelectionReason.model_validate(json.loads(row.selection_reason_json))
        except (ValueError, TypeError):
            selection_reason = None
    selection_signals = None
    if row.selection_signals_json:
        try:
            selection_signals = SelectionSignals.model_validate(
                json.loads(row.selection_signals_json)
            )
        except (ValueError, TypeError):
            selection_signals = None
    return PaperInsight(
        paper_id=row.paper_id,
        title=row.title,
        year=row.year,
        problem=row.problem or "",
        research_question=row.research_question or "",
        key_idea=row.key_idea or "",
        method=row.method or "",
        architecture=row.architecture or "",
        architecture_components=components,
        architecture_graph=graph,
        datasets=_load_json_list(row.datasets),
        baselines=_load_json_list(row.baselines),
        metrics=_load_json_list(row.metrics),
        results=_load_json_list(row.results),
        main_contribution=_load_json_list(row.main_contribution),
        limitations=_load_json_list(row.limitations),
        future_work=_load_json_list(getattr(row, "future_work", None) or "[]"),
        assumptions=_load_json_list(row.assumptions),
        research_area=_load_json_list(row.research_area),
        related_concepts=_load_json_list(row.related_concepts),
        paper_role=paper_role,
        evidence=evidence,
        status=status,
        source_scope=("abstract_only" if row.source_scope == "abstract_only" else "full_text"),
        model=row.model,
        provider=row.provider,
        analyzed_at=row.analyzed_at,
        schema_version=row.schema_version,
        prompt_version=row.prompt_version,
        why_selected=row.why_selected,
        selection_reason=selection_reason,
        selection_signals=selection_signals,
    )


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
    input_chars: int | None = None,
    output_chars: int | None = None,
    run_id: str | None = None,
    bucket_wait_ms: int | None = None,
) -> None:
    """Append one LLM-call observability row (paper, stage, model, outcome)."""
    session.add(
        LLMCallLogModel(
            paper_id=paper_id,
            run_id=run_id if run_id is not None else current_run_id(),
            stage=stage,
            provider=provider,
            model=model,
            status=status,
            failure_category=failure_category,
            attempts=attempts,
            latency_ms=latency_ms,
            input_chars=input_chars,
            output_chars=output_chars,
            bucket_wait_ms=bucket_wait_ms,
        )
    )
    session.flush()


# Serializes SQLite writes coming from concurrent pipeline coroutines (the
# router logs per request, several papers in flight at once) — SQLite only
# allows one writer.
_LLM_LOG_LOCK = threading.Lock()


def record_llm_call(
    stage: str,
    status: str,
    paper_id: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    failure_category: str | None = None,
    attempts: int = 1,
    latency_ms: int | None = None,
    input_chars: int | None = None,
    output_chars: int | None = None,
    run_id: str | None = None,
    bucket_wait_ms: int | None = None,
) -> None:
    """Log an LLM call from anywhere without a caller-owned session.

    Opens its own short session under a write lock. Observability is
    best-effort: a logging failure must never fail the pipeline, so any error
    is swallowed (a pipeline failure path still needs to raise its own error).
    """
    try:
        with _LLM_LOG_LOCK, session_scope() as session:
            log_llm_call(
                session,
                stage=stage,
                status=status,
                paper_id=paper_id,
                provider=provider,
                model=model,
                failure_category=failure_category,
                attempts=attempts,
                latency_ms=latency_ms,
                input_chars=input_chars,
                output_chars=output_chars,
                run_id=run_id,
                bucket_wait_ms=bucket_wait_ms,
            )
    except Exception as exc:  # noqa: BLE001
        _log.debug("fell back to no-op: llm_call_log write failed: %s", exc)


def list_llm_calls(limit: int = 100) -> list[dict]:
    """Most-recent LLM call log rows (newest first) for observability."""
    try:
        with session_scope() as session:
            rows = (
                session.query(LLMCallLogModel)
                .order_by(LLMCallLogModel.id.desc())
                .limit(max(1, min(limit, 1000)))
                .all()
            )
            return [
                {
                    "id": row.id,
                    "paper_id": row.paper_id,
                    "stage": row.stage,
                    "provider": row.provider,
                    "model": row.model,
                    "status": row.status,
                    "failure_category": row.failure_category,
                    "attempts": row.attempts,
                    "latency_ms": row.latency_ms,
                    "input_chars": row.input_chars,
                    "output_chars": row.output_chars,
                    "bucket_wait_ms": row.bucket_wait_ms,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
                for row in rows
            ]
    except Exception as exc:  # noqa: BLE001
        _log.warning("list_llm_calls failed: %s", exc)
        return []


def _dump_json_list(value) -> str:
    """Serialize a list for a Text column, degrading to '[]'.

    A single unserializable entry must not cost the whole run record: the run
    summary is observability, and losing it is worse than losing one item.
    """
    try:
        return json.dumps(list(value or []), default=str)
    except (TypeError, ValueError):
        return "[]"


def count_llm_calls(run_id: str) -> int:
    """How many LLM calls this run made. 0 rather than an error on failure."""
    try:
        with session_scope() as session:
            return (
                session.query(LLMCallLogModel).filter_by(run_id=run_id).count()
            )
    except Exception as exc:  # noqa: BLE001
        _log.debug("llm call count unavailable for %s: %s", run_id, exc)
        return 0


def save_run(session, **fields) -> None:
    """Upsert a run summary row.

    Upsert rather than insert because a run can legitimately be recorded twice:
    the workflow node writes the completed run, and a caller that caught a
    hard failure afterwards updates the same row to say so rather than leaving
    a "complete" summary for a run that actually died.
    """
    payload = {k: v for k, v in fields.items() if v is not None or k == "failure_reason"}
    row = session.query(RunModel).filter_by(run_id=payload["run_id"]).one_or_none()
    if row is None:
        row = RunModel(run_id=payload["run_id"], topic=payload.get("topic") or "")
        session.add(row)
    for key, value in payload.items():
        if key == "run_id":
            continue
        # The list-valued columns are TEXT, so they are serialized here rather
        # than at each call site: handing SQLAlchemy a list binds it as a
        # parameter and SQLite rejects the type outright.
        if isinstance(value, (list, tuple, set)):
            value = _dump_json_list(value)
        setattr(row, key, value)
    session.flush()


def record_run(**fields) -> bool:
    """Persist a run summary without a caller-owned session (best-effort).

    Mirrors record_llm_call: observability must never be the thing that fails a
    run. Returns whether the row was written.
    """
    if not fields.get("run_id"):
        return False
    try:
        with _LLM_LOG_LOCK, session_scope() as session:
            save_run(session, **fields)
        return True
    except Exception as exc:  # noqa: BLE001
        _log.warning("run record skipped for %s: %s", fields.get("run_id"), exc)
        return False


def record_failed_run(run_id: str, topic: str, error: str, run_mode: str | None = None) -> bool:
    """Record a run that raised before it could report its own result.

    Without this a crashed run leaves no trace at all: the workflow node that
    writes the summary never reached, and the API's job dict dies with the
    process.
    """
    return record_run(
        run_id=run_id,
        topic=topic,
        run_mode=run_mode,
        status="failed",
        failure_reason=(error or "")[:500] or None,
        errors=_dump_json_list([error]),
        finished_at=datetime.now(UTC),
    )


def load_run(run_id: str) -> dict | None:
    """One run summary as a dict, or None when it was never recorded."""
    try:
        with session_scope() as session:
            row = session.query(RunModel).filter_by(run_id=run_id).one_or_none()
            if row is None:
                return None
            return _run_to_dict(row)
    except Exception as exc:  # noqa: BLE001
        _log.warning("load_run failed for %s: %s", run_id, exc)
        return None


def _run_to_dict(row) -> dict:
    return {
        "run_id": row.run_id,
        "topic": row.topic,
        "run_mode": row.run_mode,
        "status": row.status,
        "expanded_queries": _load_json_list(row.expanded_queries),
        "searched_queries": _load_json_list(row.searched_queries),
        "raw_candidate_count": row.raw_candidate_count or 0,
        "candidate_count": row.candidate_count or 0,
        "deduplicated_count": row.deduplicated_count or 0,
        "ranked_count": row.ranked_count or 0,
        "selected_count": row.selected_count or 0,
        "corpus_size": row.corpus_size,
        "corpus_tier": row.corpus_tier,
        "processing_time_seconds": row.processing_time_seconds or 0.0,
        "failed_papers": _load_json_list(row.failed_papers),
        "llm_calls": row.llm_calls or 0,
        "failure_reason": row.failure_reason,
        "errors": _load_json_list(row.errors),
        "started_at": row.started_at.isoformat() if row.started_at else None,
        "finished_at": row.finished_at.isoformat() if row.finished_at else None,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def list_runs(limit: int = 50) -> list[dict]:
    """Most-recent run summaries (newest first) for observability."""
    try:
        with session_scope() as session:
            rows = (
                session.query(RunModel)
                .order_by(RunModel.created_at.desc(), RunModel.run_id.desc())
                .limit(max(1, min(limit, 500)))
                .all()
            )
            return [_run_to_dict(row) for row in rows]
    except Exception as exc:  # noqa: BLE001
        _log.warning("list_runs failed: %s", exc)
        return []


def result_cache_key(
    task: str,
    *,
    paper_id: str | None = None,
    content_hash: str | None = None,
    prompt_version: str | None = None,
    schema_version: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    extra: str | None = None,
) -> str:
    """Deterministic cache key: task + paper/content + prompt + schema +
    model + provider (see LLMResultCacheModel docstring)."""
    parts = [task, paper_id or "", content_hash or "", prompt_version or "",
             schema_version or "", model or "", provider or "", extra or ""]
    return sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def get_cached_result(cache_key: str) -> dict | None:
    """Return the stored JSON result for a cache key, or None on miss."""
    try:
        with session_scope() as session:
            row = (
                session.query(LLMResultCacheModel)
                .filter_by(cache_key=cache_key)
                .one_or_none()
            )
            if row is None:
                return None
            try:
                return json.loads(row.result_json)
            except Exception:  # noqa: BLE001
                _log.warning("cached result %s is not valid JSON; ignoring", cache_key[:12])
                return None
    except Exception as exc:  # noqa: BLE001
        _log.debug("cache read failed: %s", exc)
        return None


def store_cached_result(
    cache_key: str,
    task: str,
    result: dict,
    paper_id: str | None = None,
    model: str | None = None,
    provider: str | None = None,
) -> None:
    """Upsert one cached LLM result (best-effort, never raises)."""
    try:
        with _LLM_LOG_LOCK, session_scope() as session:
            row = (
                session.query(LLMResultCacheModel)
                .filter_by(cache_key=cache_key)
                .one_or_none()
            )
            if row is None:
                row = LLMResultCacheModel(cache_key=cache_key, task=task)
                session.add(row)
            row.result_json = json.dumps(result, default=str)
            row.paper_id = paper_id
            row.model = model
            row.provider = provider
            session.flush()
    except Exception as exc:  # noqa: BLE001
        _log.debug("cache write skipped: %s", exc)
