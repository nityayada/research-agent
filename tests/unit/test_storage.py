"""Unit tests for storage layer."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from research_agent.storage.db import (
    ANALYSIS_PROMPT_VERSION,
    ANALYSIS_SCHEMA_VERSION,
    Base,
    init_db,
)


@pytest.fixture
def tmp_db():
    with TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        with patch("research_agent.storage.db.get_engine") as mock_get:
            from sqlalchemy import create_engine

            engine = create_engine(f"sqlite:///{db_path}", echo=False)
            mock_get.return_value = engine
            Base.metadata.create_all(bind=engine)
            yield engine
            Base.metadata.drop_all(bind=engine)


def test_init_db_creates_tables(tmp_db):
    """init_db should create all tables without error."""
    init_db()
    # If we got here, tables exist
    from research_agent.storage.db import Base

    assert Base.metadata.tables.keys() >= {
        "runs",
        "papers",
        "paper_insights",
        "paper_chunks",
        "llm_call_log",
    }


def _parsed_record() -> dict:
    return {
        "text": "abstract words. intro words. " * 50,
        "page_texts": ["abstract words. intro words. " * 50],
        "sections": [
            {
                "title": "Introduction",
                "number": "1",
                "level": 1,
                "content": "intro words.",
                "page": 1,
                "char_start": 0,
                "char_end": 12,
            }
        ],
        "page_count": 1,
        "ocr_used": False,
        "pdf_sha256": "abc123",
        "extractor_version": "2",
        "extracted_at": "2026-01-01T00:00:00+00:00",
    }


def _chunks() -> list[dict]:
    return [
        {
            "chunk_id": "p:p1:0",
            "paper_id": "p",
            "text": "abstract words.",
            "page": 1,
            "section": "Abstract",
            "order": 0,
            "char_start": 0,
            "char_end": 15,
        },
        {
            "chunk_id": "p:p1:1",
            "paper_id": "p",
            "text": "intro words.",
            "page": 1,
            "section": "Introduction",
            "order": 1,
            "char_start": 16,
            "char_end": 28,
        },
    ]


def test_save_and_load_extraction_roundtrip(tmp_db):
    from research_agent.storage.db import load_extraction, save_extraction, session_scope

    with session_scope() as session:
        save_extraction(session, "p", "Title", _parsed_record(), _chunks(), "2")
    with session_scope() as session:
        loaded = load_extraction(session, "p", "2")
    assert loaded is not None
    assert loaded["text"] == _parsed_record()["text"]
    assert loaded["page_texts"] == _parsed_record()["page_texts"]
    assert loaded["sections"] == _parsed_record()["sections"]
    assert [c["chunk_id"] for c in loaded["chunks"]] == ["p:p1:0", "p:p1:1"]
    assert loaded["chunks"][1]["section"] == "Introduction"
    assert loaded["pdf_sha256"] == "abc123"
    assert loaded["extractor_version"] == "2"


def test_load_extraction_rejects_stale_version(tmp_db):
    from research_agent.storage.db import load_extraction, save_extraction, session_scope

    with session_scope() as session:
        save_extraction(session, "p", "Title", _parsed_record(), _chunks(), "1")
    with session_scope() as session:
        assert load_extraction(session, "p", "2") is None


def test_load_extraction_miss_returns_none(tmp_db):
    from research_agent.storage.db import load_extraction, session_scope

    with session_scope() as session:
        assert load_extraction(session, "nope", "2") is None


def _legacy_tables(tmp_db):
    Base.metadata.drop_all(bind=tmp_db)
    with tmp_db.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE papers (id INTEGER PRIMARY KEY, paper_id TEXT, title TEXT)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE paper_insights (id INTEGER PRIMARY KEY, paper_id TEXT, title TEXT)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE llm_call_log (id INTEGER PRIMARY KEY, stage TEXT, status TEXT)"
        )


def test_migrate_additive_columns_adds_new_columns(tmp_db):
    """A database created by an older generation gains the newer columns."""
    from sqlalchemy import inspect

    from research_agent.storage.db import _migrate_additive_columns

    _legacy_tables(tmp_db)
    _migrate_additive_columns(tmp_db)
    inspector = inspect(tmp_db)
    insight_cols = {c["name"] for c in inspector.get_columns("paper_insights")}
    paper_cols = {c["name"] for c in inspector.get_columns("papers")}
    log_cols = {c["name"] for c in inspector.get_columns("llm_call_log")}
    assert {"why_selected", "selection_reason_json", "selection_signals_json", "architecture_components"} <= insight_cols
    assert {"selection_reason_json", "selection_signals_json"} <= paper_cols
    assert {"input_chars", "output_chars"} <= log_cols


def test_migrate_additive_columns_is_idempotent(tmp_db):
    from sqlalchemy import inspect

    from research_agent.storage.db import _migrate_additive_columns

    _legacy_tables(tmp_db)
    for _ in range(2):
        _migrate_additive_columns(tmp_db)
    assert "architecture_components" in {c["name"] for c in inspect(tmp_db).get_columns("paper_insights")}


def test_save_extraction_replaces_chunks_on_reparse(tmp_db):
    from research_agent.storage.db import load_extraction, save_extraction, session_scope

    with session_scope() as session:
        save_extraction(session, "p", "Title", _parsed_record(), _chunks(), "2")
    with session_scope() as session:
        save_extraction(session, "p", "Title", _parsed_record(), _chunks()[:1], "2")
    with session_scope() as session:
        loaded = load_extraction(session, "p", "2")
    assert loaded is not None
    assert [c["chunk_id"] for c in loaded["chunks"]] == ["p:p1:0"]


def test_import_parsed_json_migrates_legacy_record(tmp_db):
    """A data/parsed/*.json record (even with old-shape sections) imports
    without a re-download and computes fresh chunks from the stored text."""
    from research_agent.storage.db import import_parsed_json, load_extraction, session_scope

    legacy = {
        "text": "word " * 600,
        "page_texts": ["word " * 600],
        "sections": [{"title": "A", "content": "...", "page": 1}],
        "page_count": 1,
    }
    with session_scope() as session:
        assert import_parsed_json(session, "legacy-1", "Legacy", legacy, "2") is True
    with session_scope() as session:
        loaded = load_extraction(session, "legacy-1", "2")
    assert loaded is not None
    assert len(loaded["chunks"]) >= 2
    assert import_parsed_json(session, "bad", "Bad", {"no": "text"}, "2") is False


def test_log_llm_call_appends_observability_row(tmp_db):
    from research_agent.storage.db import (
        LLMCallLogModel,
        log_llm_call,
        session_scope,
    )

    with session_scope() as session:
        log_llm_call(
            session,
            stage="extract",
            status="failed",
            paper_id="p",
            provider="groq",
            model="openai/gpt-oss-120b",
            failure_category="quota_exhausted",
            attempts=2,
        )
    with session_scope() as session:
        rows = session.query(LLMCallLogModel).filter_by(paper_id="p").all()
        assert len(rows) == 1
        assert rows[0].failure_category == "quota_exhausted"
        assert rows[0].attempts == 2


def test_analysis_version_constants_exist():
    # Version 3 is the architecture-graph generation: the extraction prompt,
    # JSON schema, and insight model all gained figure provenance and a graph,
    # so a version-2 analysis must not be reused.
    assert ANALYSIS_SCHEMA_VERSION == "3"
    assert ANALYSIS_PROMPT_VERSION == "3"


def test_save_analysis_persists_complete_and_failed(tmp_db):
    from research_agent.models.schemas import (
        Evidence,
        PaperAnalysisStatus,
        PaperInsight,
    )
    from research_agent.storage.db import (
        PaperInsightModel,
        PaperModel,
        save_analysis,
        session_scope,
    )

    complete = PaperInsight(
        paper_id="c",
        title="C",
        year=2024,
        problem="p",
        research_question="q",
        key_idea="k",
        method="m",
        architecture="a",
        paper_role=None,
        evidence=[Evidence(claim="c", section="S", page=2)],
        status=PaperAnalysisStatus.ANALYSIS_COMPLETE,
        source_scope="full_text",
        model="openai/gpt-oss-120b",
        provider="groq",
    )
    failed = PaperInsight(
        paper_id="f",
        title="F",
        problem="abstract words",
        is_metadata_only=True,
        status=PaperAnalysisStatus.ANALYSIS_FAILED,
        source_scope="abstract_only",
        analysis_error="quota exhausted",
        analysis_fail_category="quota_exhausted",
        abstract_only_summary="Problem (from abstract): abstract words",
    )
    with session_scope() as session:
        save_analysis(session, complete)
        save_analysis(session, failed)
    with session_scope() as session:
        rows = {r.paper_id: r for r in session.query(PaperInsightModel).all()}
        assert rows["c"].status == "analysis_complete"
        assert rows["c"].model == "openai/gpt-oss-120b"
        assert rows["f"].status == "analysis_failed"
        assert "abstract words" in rows["f"].problem
        papers = {p.paper_id: p for p in session.query(PaperModel).all()}
        assert papers["c"].analysis_status == "analysis_complete"
        assert papers["c"].analysis_model == "openai/gpt-oss-120b"
        assert papers["c"].retry_count == 1
        assert papers["f"].analysis_status == "analysis_failed"
        assert papers["f"].analysis_fail_category == "quota_exhausted"
        # Re-saving bumps the retry counter (retry history is visible).
        save_analysis(session, failed)
        retried = session.query(PaperModel).filter_by(paper_id="f").one()
        assert retried.retry_count == 2


def test_future_work_roundtrips_and_defaults_empty(tmp_db):
    """Author-stated future work must survive a save/load, and a paper that
    states none must come back as [] — never as a model prediction."""
    from research_agent.models.schemas import PaperAnalysisStatus, PaperInsight
    from research_agent.storage.db import load_analysis, save_analysis, session_scope

    stated = PaperInsight(
        paper_id="stated",
        title="Stated",
        status=PaperAnalysisStatus.ANALYSIS_COMPLETE,
        future_work=["scale to longer sequences", "test on lower-resource languages"],
    )
    silent = PaperInsight(
        paper_id="silent",
        title="Silent",
        status=PaperAnalysisStatus.ANALYSIS_COMPLETE,
    )
    with session_scope() as session:
        save_analysis(session, stated)
        save_analysis(session, silent)
    with session_scope() as session:
        assert load_analysis(session, "stated").future_work == [
            "scale to longer sequences",
            "test on lower-resource languages",
        ]
        # absence is a real, distinguishable state, not a missing field
        assert load_analysis(session, "silent").future_work == []


def test_migration_adds_future_work_to_existing_rows(tmp_db):
    """An insight row written before the column existed must load with an empty
    list rather than raising — every other stored field keeps the same rule."""
    from sqlalchemy import text

    from research_agent.models.schemas import PaperAnalysisStatus, PaperInsight
    from research_agent.storage.db import load_analysis, save_analysis, session_scope

    with session_scope() as session:
        save_analysis(
            session,
            PaperInsight(
                paper_id="legacy",
                title="Legacy",
                status=PaperAnalysisStatus.ANALYSIS_COMPLETE,
            ),
        )
        # simulate a pre-migration row: column absent entirely
        session.execute(text("ALTER TABLE paper_insights DROP COLUMN future_work"))
        session.commit()
    with session_scope() as session:
        from research_agent.storage.db import _migrate_additive_columns

        _migrate_additive_columns(tmp_db)
    with session_scope() as session:
        loaded = load_analysis(session, "legacy")
        assert loaded is not None
        assert loaded.future_work == []
        assert loaded.title == "Legacy"
