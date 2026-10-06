"""Unit tests for run-summary persistence (the ``runs`` table).

The ``runs`` table existed with no writer, which made a crashed run
undiagnosable: the API's job dict is in-memory, so a restart erased every trace
of it. These tests pin the writer, the projection from workflow state, and the
run-id attribution on ``llm_call_log`` -- including the LangGraph context
isolation that silently defeated the first attempt at that attribution.
"""

import asyncio
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy import inspect as sa_inspect

from research_agent.storage import db as store
from research_agent.storage.db import Base
from research_agent.workflows import graph as graph_module
from research_agent.workflows import nodes as workflow_nodes
from research_agent.workflows.graph import build_graph
from research_agent.workflows.state import initial_state


@pytest.fixture
def tmp_db():
    with TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        with patch("research_agent.storage.db.get_engine") as mock_get:
            engine = create_engine(f"sqlite:///{db_path}", echo=False)
            mock_get.return_value = engine
            Base.metadata.create_all(bind=engine)
            yield engine
            Base.metadata.drop_all(bind=engine)


def _state(**over):
    state = initial_state("transformer architectures", run_id="run-1", run_mode="field")
    state.update(over)
    return state


# --- store: save/load/upsert ---------------------------------------------------


def test_save_run_roundtrip(tmp_db):
    assert store.record_run(
        run_id="run-1",
        topic="transformer architectures",
        run_mode="field",
        status="complete",
        expanded_queries=["transformer", "attention mechanism"],
        searched_queries=["transformer"],
        raw_candidate_count=50,
        candidate_count=41,
        deduplicated_count=41,
        ranked_count=30,
        selected_count=8,
        corpus_size=8,
        corpus_tier="focused",
        failed_papers=["1706.03762"],
        llm_calls=17,
        errors=["extract: TimeoutError"],
        processing_time_seconds=91.5,
    )

    row = store.load_run("run-1")
    assert row is not None
    assert row["topic"] == "transformer architectures"
    assert row["run_mode"] == "field"
    assert row["status"] == "complete"
    assert row["expanded_queries"] == ["transformer", "attention mechanism"]
    assert row["raw_candidate_count"] == 50
    assert row["deduplicated_count"] == 41
    assert row["selected_count"] == 8
    assert row["corpus_size"] == 8
    assert row["failed_papers"] == ["1706.03762"]
    assert row["llm_calls"] == 17
    assert row["errors"] == ["extract: TimeoutError"]
    assert row["processing_time_seconds"] == 91.5


def test_load_run_missing_is_none(tmp_db):
    assert store.load_run("never-ran") is None


def test_record_run_upserts_instead_of_duplicating(tmp_db):
    """A run recorded twice must stay one row.

    The completed run and a later failure both write through here; two rows
    would make "how many runs failed" unanswerable.
    """
    store.record_run(run_id="run-1", topic="t", status="complete")
    store.record_run(run_id="run-1", topic="t", status="failed", failure_reason="boom")

    rows = store.list_runs()
    assert len(rows) == 1
    assert rows[0]["status"] == "failed"
    assert rows[0]["failure_reason"] == "boom"


def test_record_run_without_id_is_a_noop(tmp_db):
    assert store.record_run(topic="t", status="complete") is False
    assert store.list_runs() == []


def test_record_run_never_raises_on_store_failure(tmp_db):
    """A run that produced a landscape must not be failed by its own summary."""
    with patch.object(store, "session_scope", side_effect=RuntimeError("db gone")):
        assert store.record_run(run_id="run-1", topic="t", status="complete") is False


def test_record_failed_run_is_idempotent(tmp_db):
    assert store.record_failed_run("run-1", "t", "RuntimeError: boom", run_mode="field")
    assert store.record_failed_run("run-1", "t", "RuntimeError: boom", run_mode="field")

    rows = store.list_runs()
    assert len(rows) == 1
    assert rows[0]["status"] == "failed"
    assert "boom" in rows[0]["failure_reason"]


def test_list_runs_is_newest_first(tmp_db):
    store.record_run(run_id="run-a", topic="a", status="complete")
    store.record_run(run_id="run-b", topic="b", status="complete")
    store.record_run(run_id="run-c", topic="c", status="complete")
    assert [r["run_id"] for r in store.list_runs()] == ["run-c", "run-b", "run-a"]


def test_list_runs_degrades_to_empty_on_failure(tmp_db):
    with patch.object(store, "session_scope", side_effect=RuntimeError("db gone")):
        assert store.list_runs() == []


# --- store: llm call attribution ----------------------------------------------


def test_llm_calls_inherit_the_bound_run_id(tmp_db):
    token = store.set_current_run_id("run-42")
    try:
        store.record_llm_call(stage="extract", status="success", paper_id="p1")
    finally:
        store.reset_current_run_id(token)
    store.record_llm_call(stage="health", status="success")

    assert store.count_llm_calls("run-42") == 1
    with store.session_scope() as session:
        unbound = session.execute(
            text("SELECT COUNT(*) FROM llm_call_log WHERE run_id IS NULL")
        ).scalar()
    assert unbound == 1


def test_count_llm_calls_is_zero_for_unknown_run(tmp_db):
    assert store.count_llm_calls("nope") == 0


def test_explicit_run_id_overrides_the_context(tmp_db):
    token = store.set_current_run_id("run-ctx")
    try:
        store.record_llm_call(stage="map", status="success", run_id="run-explicit")
    finally:
        store.reset_current_run_id(token)
    assert store.count_llm_calls("run-explicit") == 1
    assert store.count_llm_calls("run-ctx") == 0


# --- migration -----------------------------------------------------------------


def test_migration_adds_new_columns_to_a_legacy_runs_table(tmp_db):
    """``create_all`` never ALTERs, so a DB created before these columns shipped
    would raise on every insert instead of storing the run."""
    legacy = """
        CREATE TABLE runs (
            run_id VARCHAR PRIMARY KEY,
            topic VARCHAR NOT NULL,
            expanded_queries TEXT,
            candidate_count INTEGER,
            deduplicated_count INTEGER,
            ranked_count INTEGER,
            selected_count INTEGER,
            processing_time_seconds FLOAT,
            failed_papers TEXT,
            llm_calls INTEGER,
            errors TEXT,
            created_at DATETIME
        )
    """
    with tmp_db.begin() as conn:
        conn.exec_driver_sql("DROP TABLE runs")
        conn.exec_driver_sql(legacy)

    store.init_db()

    cols = {c["name"] for c in sa_inspect(tmp_db).get_columns("runs")}
    assert {
        "run_mode",
        "status",
        "searched_queries",
        "raw_candidate_count",
        "corpus_size",
        "corpus_tier",
        "failure_reason",
        "started_at",
        "finished_at",
    } <= cols
    assert "run_id" in {c["name"] for c in sa_inspect(tmp_db).get_columns("llm_call_log")}


def test_migration_indexes_run_id_on_a_migrated_table(tmp_db):
    """ALTER TABLE ADD COLUMN cannot attach an index, so a migrated database
    keeps run_id unindexed and every per-run call count becomes a table scan."""
    store.init_db()
    indexes = {i["name"] for i in sa_inspect(tmp_db).get_indexes("llm_call_log")}
    assert "ix_llm_call_log_run_id" in indexes


def test_ensure_indexes_tolerates_a_missing_table(tmp_db):
    """Index creation is best-effort: it must not stop startup on a database
    that does not have every table yet."""
    with tmp_db.begin() as conn:
        conn.exec_driver_sql("DROP TABLE llm_call_log")
    store._ensure_indexes(tmp_db)


def test_llm_call_log_round_trips_bucket_wait_ms(tmp_db):
    """Per-call throttle attribution survives persist + list, so /llm-calls can
    answer "which call blocked the run longest"."""
    store.record_llm_call(
        stage="extract",
        status="success",
        paper_id="p1",
        model="openai/gpt-oss-120b",
        bucket_wait_ms=7_500,
    )
    store.record_llm_call(stage="health", status="success")
    rows = store.list_llm_calls()
    assert rows[0]["stage"] == "health"
    assert rows[0]["bucket_wait_ms"] is None
    extract_row = next(r for r in rows if r["stage"] == "extract")
    assert extract_row["bucket_wait_ms"] == 7_500


def test_migration_adds_bucket_wait_ms_to_a_legacy_llm_call_log(tmp_db):
    """``create_all`` never ALTERs, so a llm_call_log created before the
    bucket_wait_ms column shipped would raise on every insert without the
    additive migration."""
    legacy = """
        CREATE TABLE llm_call_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id VARCHAR,
            paper_id VARCHAR,
            stage VARCHAR NOT NULL,
            provider VARCHAR,
            model VARCHAR,
            status VARCHAR NOT NULL,
            failure_category VARCHAR,
            attempts INTEGER,
            latency_ms INTEGER,
            input_chars INTEGER,
            output_chars INTEGER,
            created_at DATETIME
        )
    """
    with tmp_db.begin() as conn:
        conn.exec_driver_sql("DROP TABLE llm_call_log")
        conn.exec_driver_sql(legacy)

    store.init_db()

    cols = {c["name"] for c in sa_inspect(tmp_db).get_columns("llm_call_log")}
    assert "bucket_wait_ms" in cols
    store.record_llm_call(stage="extract", status="success", bucket_wait_ms=2_500)
    rows = store.list_llm_calls()
    assert rows[0]["bucket_wait_ms"] == 2_500


# --- workflow: run id binding --------------------------------------------------


def test_bound_to_run_binds_a_sync_node(tmp_db):
    seen = {}

    def node(state):
        seen["run_id"] = store.current_run_id()
        return {}

    graph_module._bound_to_run(node)({"run_id": "run-7"})
    assert seen["run_id"] == "run-7"


async def test_bound_to_run_keeps_a_node_awaitable(tmp_db):
    """A single sync wrapper would make every async node a coroutine that is
    never awaited -- LangGraph would report a returned coroutine as the node's
    state and the run would end with an empty landscape."""
    seen = {}

    async def node(state):
        seen["run_id"] = await asyncio.to_thread(store.current_run_id)
        return {}

    wrapped = graph_module._bound_to_run(node)
    assert inspect.iscoroutinefunction(wrapped)
    result = await wrapped({"run_id": "run-8"})
    assert result == {}
    assert seen["run_id"] == "run-8"


def test_graph_wraps_every_node_and_ends_with_record_run():
    app = build_graph()
    nodes = set(app.get_graph().nodes)
    assert "record_run" in nodes
    edges = {(e.source, e.target) for e in app.get_graph().edges}
    assert ("landscape", "record_run") in edges
    assert ("record_run", "__end__") in edges


# --- workflow: ensure_run_id ---------------------------------------------------


def test_ensure_run_id_generates_an_id_when_absent(tmp_db):
    update = workflow_nodes.ensure_run_id(initial_state("t"))
    assert update["run_id"]
    assert "started_epoch" in update["run_metadata"]


def test_ensure_run_id_still_starts_the_clock_when_the_caller_supplied_one(tmp_db):
    """The API always passes a run_id, so an early return here would leave every
    API run reporting 0.0s."""
    update = workflow_nodes.ensure_run_id(initial_state("t", run_id="run-9"))
    assert "run_id" not in update
    assert update["run_metadata"]["started_epoch"] > 0


def test_ensure_run_id_does_not_restart_the_clock(tmp_db):
    """Re-running the node must not reset the start time, or a resumed run
    would report only the time since the resume."""
    state = _state(run_metadata={"started_epoch": 123.0})
    assert workflow_nodes.ensure_run_id(state) == {}


# --- workflow: record_run_node -------------------------------------------------


def test_record_run_node_persists_the_summary(tmp_db):
    state = _state(
        expanded_queries=["transformer", "attention"],
        candidate_papers=[object(), object()],
        ranked_papers=[object()],
        selected_papers=[object(), object()],
        run_metadata={
            "started_epoch": 1000.0,
            "raw_count": 50,
            "candidate_count": 41,
            "selected_count": 2,
            "corpus_size": 2,
            "corpus_tier": "focused",
            "searched_queries": ["transformer"],
            "failed_papers": ["p1"],
        },
    )
    assert workflow_nodes.record_run_node(state) == {}

    row = store.load_run("run-1")
    assert row is not None
    assert row["topic"] == "transformer architectures"
    assert row["status"] == "complete"
    assert row["raw_candidate_count"] == 50
    assert row["candidate_count"] == 41
    assert row["ranked_count"] == 1
    assert row["selected_count"] == 2
    assert row["corpus_tier"] == "focused"
    assert row["searched_queries"] == ["transformer"]
    assert row["failed_papers"] == ["p1"]
    assert row["processing_time_seconds"] > 0
    assert row["started_at"] is not None and row["finished_at"] is not None


def test_record_run_node_reports_degraded_when_errors_accumulated(tmp_db):
    state = _state(errors=["map/themes: provider quota exhausted"])
    workflow_nodes.record_run_node(state)
    row = store.load_run("run-1")
    assert row["status"] == "degraded"
    assert row["errors"] == ["map/themes: provider quota exhausted"]


def test_record_run_node_does_not_degrade_on_citation_throttling(tmp_db):
    """A throttled Semantic Scholar is not a spent LLM budget.

    Both shapes a citation failure arrives in must be advisory: the one the
    client appends itself and the one citations_node wraps around. The failure
    stays visible in `errors` -- it is only the status that ignores it.
    """
    state = _state(
        errors=[
            "Semantic Scholar citation enrichment failed: HTTPStatusError: 429",
            "citations: RuntimeError: connection reset",
        ]
    )
    workflow_nodes.record_run_node(state)
    row = store.load_run("run-1")
    assert row["status"] == "complete"
    assert len(row["errors"]) == 2


def test_record_run_node_degrades_beside_an_advisory_citation_error(tmp_db):
    """One real failure still degrades a run that also hit citation throttling."""
    state = _state(
        errors=[
            "Semantic Scholar citation enrichment failed: HTTPStatusError: 429",
            "map/themes: provider quota exhausted",
        ]
    )
    workflow_nodes.record_run_node(state)
    row = store.load_run("run-1")
    assert row["status"] == "degraded"


def test_record_run_node_reports_no_relevant_papers(tmp_db):
    """An empty result from a relevance floor is a different outcome from a run
    that found papers and could not synthesize them."""
    state = _state(run_metadata={"no_relevant_papers": True, "failure_reason": "no_relevant_papers"})
    workflow_nodes.record_run_node(state)
    row = store.load_run("run-1")
    assert row["status"] == "no_relevant_papers"
    assert row["failure_reason"] == "no_relevant_papers"


def test_record_run_node_without_a_run_id_writes_nothing(tmp_db):
    state = initial_state("t")
    assert workflow_nodes.record_run_node(state) == {}
    assert store.list_runs() == []


def test_record_run_node_counts_the_runs_llm_calls(tmp_db):
    token = store.set_current_run_id("run-1")
    try:
        for _ in range(3):
            store.record_llm_call(stage="extract", status="success")
    finally:
        store.reset_current_run_id(token)
    workflow_nodes.record_run_node(_state())
    assert store.load_run("run-1")["llm_calls"] == 3


def test_record_run_node_survives_a_store_failure(tmp_db):
    with patch.object(store, "record_run", side_effect=RuntimeError("db gone")):
        assert workflow_nodes.record_run_node(_state()) == {}


def test_record_run_node_tolerates_missing_metadata(tmp_db):
    workflow_nodes.record_run_node(_state(run_metadata={}))
    row = store.load_run("run-1")
    assert row["candidate_count"] == 0
    assert row["processing_time_seconds"] == 0.0
    assert row["started_at"] is None


def test_run_summary_survives_json_only_text(tmp_db):
    """Columns are TEXT, so a non-serializable value must cost the run summary
    only that one field rather than the whole row."""
    with store.session_scope() as session:
        store.save_run(session, run_id="run-x", topic="t", errors=[{"bad": object()}])
    row = store.load_run("run-x")
    assert row["run_id"] == "run-x"
    assert isinstance(json.loads(json.dumps(row["errors"])), list)