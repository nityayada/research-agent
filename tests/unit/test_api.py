"""Unit tests for the FastAPI jobs API (graph streaming mocked)."""

import asyncio
import time
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from research_agent.api.app import create_app
from research_agent.discovery.exact_match import ExactMatchProbe
from research_agent.models.schemas import PaperInsight, PaperMetadata, PaperRole


@pytest.fixture(autouse=True)
def _mock_llm_healthcheck():
    # The startup lifespan runs check_llm_health (a provider network call).
    # Tests must stay hermetic: default to a healthy provider.
    with patch(
        "research_agent.api.app.check_llm_health",
        AsyncMock(return_value=(True, "test provider ok")),
    ):
        yield


@pytest.fixture(autouse=True)
def _no_exact_match():
    # Every POST /research does an arXiv exact-title lookup first. Default it to
    # "no exact match" (field mode) so existing tests stay hermetic; the paper-mode
    # tests below override this.
    with patch(
        "research_agent.api.app.probe_exact_paper_match",
        AsyncMock(return_value=ExactMatchProbe(None)),
    ):
        yield


class _FakeGraph:
    """Mimics the compiled LangGraph's ``astream`` event interface."""

    def __init__(self, events=None, error=None, hang=False):
        self._events = events or []
        self._error = error
        self._hang = hang

    async def astream(self, state):
        if self._error is not None:
            raise self._error
        if self._hang:
            await asyncio.sleep(5)
            return
            yield  # pragma: no cover - unreachable, keeps this an async gen
        for node, update in self._events:
            yield {node: update}


def _completed_events() -> list:
    return [
        ("expand_queries", {"expanded_queries": ["RAG"]}),
        (
            "landscape",
            {
                "research_landscape": {
                    "topic": "RAG",
                    "overview": "overview",
                    "key_papers": [{"paper_id": "1"}],
                    "themes": [],
                    "timeline": [],
                    "relationships": [],
                    "reading_path": [],
                    "current_directions": [],
                    "sources": [],
                },
                "selected_papers": [],
                "errors": ["parse bad-id: pdf corrupt"],
                "run_metadata": {
                    "raw_count": 10,
                    "candidate_count": 8,
                    "failed_papers": ["bad-id"],
                },
            },
        ),
    ]


def _wait_for(client: TestClient, research_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/research/{research_id}")
        assert resp.status_code == 200
        if resp.json()["status"] == "completed":
            return resp.json()
        time.sleep(0.05)
    raise AssertionError("job did not complete in time")


class _AdvancingClock:
    """Deterministic time.monotonic for union-wait tests (same trick as
    test_timing.py): swap llm_client's `time` module and advance it between
    begin/end_throttle_wait to get an exact union interval."""

    def __init__(self, start: float = 1000.0):
        self._now = start

    def monotonic(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


def _insights_events() -> list:
    insight_1 = PaperInsight(
        paper_id="1",
        title="Paper One",
        year=2023,
        problem="The problem.",
        research_question="The question?",
        key_idea="The idea.",
        method="The method.",
        architecture="The architecture.",
        datasets=["NQ"],
        research_area=["IR"],
        paper_role=PaperRole.CORE_METHOD,
    )
    insight_2 = PaperInsight(
        paper_id="2",
        title="Paper Two",
        year=2025,
        problem="Problem two.",
        research_question="Question two?",
        key_idea="Idea two.",
        method="Method two.",
        architecture="Architecture two.",
        paper_role=PaperRole.MAJOR_IMPROVEMENT,
    )
    paper_1 = PaperMetadata(
        paper_id="1", title="Paper One", combined_score=0.8, llm_relevance=0.7, llm_reason="core"
    )
    paper_2 = PaperMetadata(
        paper_id="2", title="Paper Two", combined_score=0.6, llm_relevance=0.5, llm_reason="advance"
    )
    return [
        ("extract", {"paper_insights": [insight_1, insight_2]}),
        ("select", {"selected_papers": [paper_1, paper_2]}),
        (
            "landscape",
            {
                "research_landscape": {
                    "topic": "RAG",
                    "overview": "overview",
                    "key_papers": [
                        {"paper_id": "1", "title": "Paper One"},
                        {"paper_id": "2", "title": "Paper Two"},
                    ],
                    "themes": [],
                    "timeline": [],
                    "relationships": [],
                    "reading_path": [],
                    "current_directions": [],
                    "sources": [],
                },
                "errors": [],
                "run_metadata": {"parsed_count": 2, "failed_papers": []},
            },
        ),
    ]


def test_submit_and_poll_to_completed():
    app = create_app()
    with (
        patch(
            "research_agent.api.app.build_graph",
            return_value=_FakeGraph(events=_completed_events()),
        ),
        TestClient(app) as client,
    ):
        resp = client.post("/research", json={"topic": "RAG"})
        assert resp.status_code == 202
        research_id = resp.json()["research_id"]

        status = _wait_for(client, research_id)
        assert status["topic"] == "RAG"
        assert status["progress"] == 1.0
        assert status["errors"] == ["parse bad-id: pdf corrupt"]
        assert status["run_metadata"]["candidate_count"] == 8

        landscape = client.get(f"/research/{research_id}/landscape")
        assert landscape.status_code == 200
        assert landscape.json()["topic"] == "RAG"

        papers = client.get(f"/research/{research_id}/papers")
        assert papers.status_code == 200
        assert papers.json() == {"papers": []}


def test_resubmit_same_topic_reuses_job():
    app = create_app()
    built = {"count": 0}

    def counting_graph():
        built["count"] += 1
        return _FakeGraph(events=_completed_events())

    with (
        patch("research_agent.api.app.build_graph", side_effect=counting_graph),
        TestClient(app) as client,
    ):
        first = client.post("/research", json={"topic": "RAG"}).json()
        # Normalization: trailing punctuation/case/whitespace hits the cache too.
        second = client.post("/research", json={"topic": " RAG! "}).json()
        assert second["research_id"] == first["research_id"]
        assert second["cached"] is True
        assert first["cached"] is False
        # Reusing a run is instant and only ever starts ONE graph. Poll the
        # first job to completion (worker thread runs build_graph) then confirm
        # the cached resubmit didn't spawn a second one.
        _wait_for(client, first["research_id"])
        assert built["count"] == 1


def test_resubmit_after_failure_starts_fresh():
    app = create_app()

    def failing_graph():
        return _FakeGraph(error=RuntimeError("boom"))

    with (
        patch("research_agent.api.app.build_graph", side_effect=failing_graph),
        TestClient(app) as client,
    ):
        first_id = client.post("/research", json={"topic": "RAG"}).json()["research_id"]
        deadline = time.time() + 10.0
        while time.time() < deadline:
            status = client.get(f"/research/{first_id}").json()
            if status["status"] == "failed":
                break
            time.sleep(0.05)
        assert status["status"] == "failed"

        # A failed run must not be served from cache; a new job is created.
        second = client.post("/research", json={"topic": "RAG"}).json()
        assert second["research_id"] != first_id
        assert second["cached"] is False
        assert second["status"] == "queued"


def test_submit_while_degraded_warns_but_still_runs():
    # Requirement: pre-run degraded check. If the LLM quota is already
    # exhausted, warn up front but do NOT block — the run still completes in
    # degraded (metadata-only) mode.
    app = create_app()
    with (
        patch(
            "research_agent.api.app.build_graph",
            return_value=_FakeGraph(events=_completed_events()),
        ),
        patch("research_agent.api.app.is_llm_degraded", return_value=True),
        TestClient(app) as client,
    ):
        resp = client.post("/research", json={"topic": "RAG"})
        assert resp.status_code == 202
        created = resp.json()
        assert created["warning"] is not None
        assert "LLM quota" in created["warning"]

        status = _wait_for(client, created["research_id"])
        assert status["status"] == "completed"
        # The completed run is labeled degraded so the UI can show a banner.
        assert status["run_metadata"]["llm_degraded"] is True

        # Re-submitting the same topic reuses the job and keeps the warning.
        again = client.post("/research", json={"topic": "RAG"}).json()
        assert again["cached"] is True
        assert again["warning"] == created["warning"]


def test_submit_with_healthy_quota_has_no_warning():
    app = create_app()
    with (
        patch("research_agent.api.app.build_graph", return_value=_FakeGraph(hang=True)),
        TestClient(app) as client,
    ):
        resp = client.post("/research", json={"topic": "RAG"})
        assert resp.status_code == 202
        assert resp.json()["warning"] is None


def test_health_endpoint_reports_llm_status():
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["llm_degraded"] is False
        assert body["llm_health"]["ok"] is True


def test_submit_warns_when_preflight_found_llm_unavailable():
    # A failed startup preflight (retired model, bad key) must warn up front
    # instead of after a full wasted run.
    app = create_app()
    with (
        patch("research_agent.api.app.build_graph", return_value=_FakeGraph(hang=True)),
        TestClient(app) as client,
    ):
        app.state.llm_health = {
            "ok": False,
            "detail": "model llama-3.3-70b-versatile is NOT served by the provider",
        }
        resp = client.post("/research", json={"topic": "RAG"})
        assert resp.status_code == 202
        assert "LLM looks unavailable" in resp.json()["warning"]
        assert "NOT served" in resp.json()["warning"]


def test_landscape_before_completion_returns_409():
    app = create_app()

    with (
        patch("research_agent.api.app.build_graph", return_value=_FakeGraph(hang=True)),
        TestClient(app) as client,
    ):
        resp = client.post("/research", json={"topic": "RAG"})
        research_id = resp.json()["research_id"]
        landscape = client.get(f"/research/{research_id}/landscape")
        assert landscape.status_code == 409


def test_unknown_job_returns_404():
    app = create_app()
    with TestClient(app) as client:
        assert client.get("/research/nope").status_code == 404
        assert client.get("/research/nope/landscape").status_code == 404
        assert client.get("/research/nope/insights").status_code == 404


def test_insights_endpoint_after_completion():
    app = create_app()
    with (
        patch(
            "research_agent.api.app.build_graph",
            return_value=_FakeGraph(events=_insights_events()),
        ),
        TestClient(app) as client,
    ):
        research_id = client.post("/research", json={"topic": "RAG"}).json()["research_id"]
        _wait_for(client, research_id)

        resp = client.get(f"/research/{research_id}/insights")
        assert resp.status_code == 200
        insights = resp.json()["insights"]
        assert len(insights) == 2
        first = insights[0]
        assert first["paper_id"] == "1"
        assert first["problem"] == "The problem."
        assert first["method"] == "The method."
        assert first["architecture"] == "The architecture."
        assert first["paper_role"] == "core_method"
        assert first["combined_score"] == 0.8
        assert first["llm_relevance"] == 0.7
        assert first["llm_reason"] == "core"
        assert first["evidence"] == []
        assert insights[1]["paper_role"] == "major_improvement"


def test_insights_before_completion_returns_409():
    app = create_app()
    with (
        patch("research_agent.api.app.build_graph", return_value=_FakeGraph(hang=True)),
        TestClient(app) as client,
    ):
        research_id = client.post("/research", json={"topic": "RAG"}).json()["research_id"]
        resp = client.get(f"/research/{research_id}/insights")
        assert resp.status_code == 409


def test_empty_topic_rejected():
    app = create_app()
    with TestClient(app) as client:
        assert client.post("/research", json={"topic": ""}).status_code == 422


def test_node_progress_includes_citations_stage():
    import importlib

    api_app = importlib.import_module("research_agent.api.app")
    assert "citations" in api_app._NODE_PROGRESS
    assert api_app._NODE_PROGRESS["citations"][1] == 0.32


def test_failed_job_reports_error():
    app = create_app()
    with (
        patch(
            "research_agent.api.app.build_graph",
            return_value=_FakeGraph(error=RuntimeError("boom")),
        ),
        TestClient(app) as client,
    ):
        research_id = client.post("/research", json={"topic": "RAG"}).json()["research_id"]
        deadline = time.time() + 10.0
        while time.time() < deadline:
            status = client.get(f"/research/{research_id}").json()
            if status["status"] == "failed":
                break
            time.sleep(0.05)
        assert status["status"] == "failed"
        assert "boom" in (status["error"] or "")


def _retry_job() -> dict:
    from research_agent.models.schemas import PaperAnalysisStatus

    ok_paper = PaperMetadata(paper_id="ok", title="OK", abstract="a")
    bad_paper = PaperMetadata(paper_id="bad", title="Bad", abstract="b")
    ok_insight = PaperInsight(
        paper_id="ok",
        title="OK",
        problem="p",
        research_question="q",
        key_idea="k",
        method="m",
        architecture="a",
        status=PaperAnalysisStatus.ANALYSIS_COMPLETE,
        source_scope="full_text",
    )
    bad_insight = PaperInsight(
        paper_id="bad",
        title="Bad",
        problem="b",
        is_metadata_only=True,
        status=PaperAnalysisStatus.ANALYSIS_FAILED,
        source_scope="abstract_only",
        analysis_fail_category="quota_exhausted",
    )
    return {
        "research_id": "r1",
        "topic": "RAG",
        "status": "completed",
        "stage": "completed",
        "progress": 1.0,
        "error": None,
        "errors": [],
        "run_metadata": {"overall": "partial"},
        "result": {
            "topic": "RAG",
            "selected_papers": [ok_paper, bad_paper],
            "documents": [
                {"paper_id": "ok", "text": "ok text", "sections": []},
                {"paper_id": "bad", "text": "bad text", "sections": []},
            ],
            "paper_insights": [ok_insight, bad_insight],
            "themes": [],
            "relationships": [],
            "timeline": [],
            "reading_path": [],
            "research_landscape": {"topic": "RAG"},
            "errors": [],
            "run_metadata": {"overall": "partial"},
        },
    }


def test_retry_analysis_reruns_only_failed_papers():
    from research_agent.workflows import nodes as workflow_nodes

    app = create_app()
    app.state.jobs["r1"] = _retry_job()
    fixed = PaperInsight(
        paper_id="bad",
        title="Bad",
        problem="p",
        research_question="q",
        key_idea="k",
        method="m",
        architecture="a",
    )
    seen: dict = {}

    async def fake_extract(state):
        seen["selected"] = [p.paper_id for p in state["selected_papers"]]
        return {
            "paper_insights": [fixed],
            "errors": [],
            "run_metadata": dict(state.get("run_metadata", {})),
        }

    async def _passthrough(state):
        return {}

    with (
        patch.object(workflow_nodes, "extract_node", side_effect=fake_extract),
        patch.object(workflow_nodes, "select_node", side_effect=_passthrough),
        patch.object(workflow_nodes, "map_node", side_effect=_passthrough),
        patch.object(workflow_nodes, "timeline_node", side_effect=_passthrough),
        patch.object(workflow_nodes, "reading_path_node", side_effect=_passthrough),
        patch.object(
            workflow_nodes,
            "landscape_node",
            AsyncMock(
                return_value={
                    "research_landscape": {"topic": "RAG"},
                    "run_metadata": {"overall": "complete"},
                }
            ),
        ),
        TestClient(app) as client,
    ):
        resp = client.post("/research/r1/retry-analysis")
        assert resp.status_code == 202
        body = resp.json()
        # Only the failed paper is retried; the complete one is untouched.
        assert body["retried"] == ["bad"]
        assert body["needs_parse"] == []
        status = _wait_for(client, "r1")
        assert status["status"] == "completed"
    assert seen["selected"] == ["bad"]
    insights = {i.paper_id: i for i in app.state.jobs["r1"]["result"]["paper_insights"]}
    assert insights["bad"].problem == "p"
    assert insights["ok"].problem == "p"  # untouched original still present


def test_retry_analysis_reports_papers_needing_parse():
    app = create_app()
    job = _retry_job()
    # "bad" has no stored document: retry cannot proceed without re-download.
    job["result"]["documents"] = [d for d in job["result"]["documents"] if d["paper_id"] != "bad"]
    app.state.jobs["r1"] = job
    with TestClient(app) as client:
        resp = client.post("/research/r1/retry-analysis")
        assert resp.status_code == 202
        body = resp.json()
        assert body["retried"] == []
        assert body["needs_parse"] == ["bad"]


def test_retry_analysis_nothing_to_do_when_all_complete():
    from research_agent.models.schemas import PaperAnalysisStatus

    app = create_app()
    job = _retry_job()
    for insight in job["result"]["paper_insights"]:
        insight.status = PaperAnalysisStatus.ANALYSIS_COMPLETE
        insight.source_scope = "full_text"
    app.state.jobs["r1"] = job
    with TestClient(app) as client:
        resp = client.post("/research/r1/retry-analysis")
        assert resp.status_code == 202
        assert resp.json()["retried"] == []
        assert "nothing to retry" in resp.json()["detail"]


def test_retry_analysis_unknown_job_404s():
    app = create_app()
    with TestClient(app) as client:
        assert client.post("/research/nope/retry-analysis").status_code == 404


def test_llm_calls_endpoint_lists_observability_rows():
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/llm-calls")
        assert resp.status_code == 200
        body = resp.json()
        assert "calls" in body
        assert isinstance(body["calls"], list)
        limit_resp = client.get("/llm-calls?limit=5")
        assert limit_resp.status_code == 200
        assert len(limit_resp.json()["calls"]) <= 5


# --- Phase 4: mode resolution ----------------------------------------------------


def _submit(client: TestClient, topic: str, **body) -> dict:
    resp = client.post("/research", json={"topic": topic, **body})
    assert resp.status_code == 202, resp.text
    return resp.json()


def test_exact_title_query_reports_paper_mode():
    matched = PaperMetadata(
        paper_id="1706.03762",
        title="Attention Is All You Need",
        authors=["Vaswani et al."],
        abstract="The dominant sequence transduction models...",
        pdf_url="https://arxiv.org/pdf/1706.03762",
    )
    app = create_app()
    with (
        patch(
            "research_agent.api.app.probe_exact_paper_match",
            AsyncMock(return_value=ExactMatchProbe(matched)),
        ),
        patch("research_agent.api.app.build_graph", return_value=_FakeGraph(_completed_events())),
    ):
        client = TestClient(app)
        with client:
            created = _submit(client, "Attention Is All You Need")
            status = _wait_for(client, created["research_id"])
    assert created["run_mode"] == "paper"
    assert created["exact_match"]["paper_id"] == "1706.03762"
    assert status["run_mode"] == "paper"
    assert status["exact_match"]["title"] == "Attention Is All You Need"


def test_topic_query_reports_field_mode():
    app = create_app()
    with (
        patch(
            "research_agent.api.app.probe_exact_paper_match",
            AsyncMock(return_value=ExactMatchProbe(None)),
        ),
        patch("research_agent.api.app.build_graph", return_value=_FakeGraph(_completed_events())),
    ):
        client = TestClient(app)
        with client:
            created = _submit(client, "retrieval augmented generation")
    assert created["run_mode"] == "field"
    assert created["exact_match"] is None


def test_paper_mode_seeds_the_matched_paper_as_the_only_candidate():
    matched = PaperMetadata(
        paper_id="1706.03762",
        title="Attention Is All You Need",
        authors=["Vaswani et al."],
        abstract="abs",
        pdf_url="https://arxiv.org/pdf/1706.03762",
    )
    seen: dict = {}

    class _CapturingGraph(_FakeGraph):
        async def astream(self, state):
            seen.update(state)
            async for event in super().astream(state):
                yield event

    app = create_app()
    with (
        patch(
            "research_agent.api.app.probe_exact_paper_match",
            AsyncMock(return_value=ExactMatchProbe(matched)),
        ),
        patch("research_agent.api.app.build_graph", return_value=_CapturingGraph(_completed_events())),
    ):
        client = TestClient(app)
        with client:
            created = _submit(client, "Attention Is All You Need")
            _wait_for(client, created["research_id"])
    assert seen["run_mode"] == "paper"
    assert seen["exact_match_paper_id"] == "1706.03762"
    assert [p.paper_id for p in seen["candidate_papers"]] == ["1706.03762"]
    # Canonical so it keeps its guaranteed slot through select_node.
    assert seen["candidate_papers"][0].is_canonical is True


def test_mode_field_forces_landscape_even_for_an_exact_title():
    app = create_app()
    with patch(
        "research_agent.api.app.probe_exact_paper_match",
        AsyncMock(return_value=ExactMatchProbe(PaperMetadata(
            paper_id="1706.03762", title="Attention Is All You Need", abstract="abs"
        ))),
    ) as fake, patch(
        "research_agent.api.app.build_graph", return_value=_FakeGraph(_completed_events())
    ):
        client = TestClient(app)
        with client:
            created = _submit(client, "Attention Is All You Need", mode="field")
    assert created["run_mode"] == "field"
    # "field" means don't even look it up: a user-chosen escape hatch must not
    # pay for a lookup it will ignore.
    fake.assert_not_awaited()


def test_mode_paper_still_requires_an_exact_match():
    # Forcing paper mode with a topic that is not a paper title must not invent
    # a paper; it falls back to field mode.
    app = create_app()
    with (
        patch(
            "research_agent.api.app.probe_exact_paper_match",
            AsyncMock(return_value=ExactMatchProbe(None)),
        ),
        patch("research_agent.api.app.build_graph", return_value=_FakeGraph(_completed_events())),
    ):
        client = TestClient(app)
        with client:
            created = _submit(client, "some broad topic", mode="paper")
    assert created["run_mode"] == "field"


def test_paper_and_field_modes_do_not_share_a_cached_job():
    # Same title, two intents: the single-paper run must not be served to
    # someone who asked for the landscape (or vice versa).
    matched = PaperMetadata(
        paper_id="1706.03762", title="Attention Is All You Need", abstract="abs"
    )
    app = create_app()
    with (
        patch(
            "research_agent.api.app.probe_exact_paper_match",
            AsyncMock(return_value=ExactMatchProbe(matched)),
        ),
        patch("research_agent.api.app.build_graph", return_value=_FakeGraph(_completed_events())),
    ):
        client = TestClient(app)
        with client:
            paper_job = _submit(client, "Attention Is All You Need")
            _wait_for(client, paper_job["research_id"])
            with patch(
                "research_agent.api.app.probe_exact_paper_match",
                AsyncMock(return_value=ExactMatchProbe(None)),
            ):
                field_job = _submit(client, "Attention Is All You Need", mode="field")
    assert field_job["research_id"] != paper_job["research_id"]
    assert field_job["run_mode"] == "field"
    assert field_job["cached"] is False


def test_exact_match_lookup_failure_falls_back_to_field_mode():
    app = create_app()
    with (
        patch(
            "research_agent.api.app.probe_exact_paper_match",
            AsyncMock(side_effect=RuntimeError("arxiv down")),
        ),
        patch("research_agent.api.app.build_graph", return_value=_FakeGraph(_completed_events())),
    ):
        client = TestClient(app)
        with client:
            created = _submit(client, "Attention Is All You Need")
    assert created["run_mode"] == "field"


# --- Phase 4 regression: empty landscape must still be shaped ----------------


def test_shaped_landscape_backs_every_collection_with_a_list():
    from research_agent.api.app import _shaped_landscape

    # What a no-relevant-papers run used to send: an empty object.
    shaped = _shaped_landscape({})
    for field in (
        "key_papers",
        "themes",
        "timeline",
        "relationships",
        "reading_path",
        "current_directions",
        "sources",
    ):
        assert shaped[field] == []
    # A missing/non-dict value is shaped too.
    assert _shaped_landscape(None)["key_papers"] == []


def test_shaped_landscape_coerces_bad_field_types():
    from research_agent.api.app import _shaped_landscape

    shaped = _shaped_landscape({"topic": "sdfg", "key_papers": None, "themes": "nope"})
    assert shaped["topic"] == "sdfg"
    assert shaped["key_papers"] == []
    assert shaped["themes"] == []


def test_landscape_endpoint_never_returns_a_bare_empty_object():
    # Simulate a completed job whose landscape stage produced nothing; the
    # endpoint must still return the full shape, not `{}`.
    app = create_app()
    with patch("research_agent.api.app.build_graph", return_value=_FakeGraph([
        ("landscape", {"research_landscape": {}, "run_metadata": {}, "errors": []}),
    ])):
        client = TestClient(app)
        with client:
            created = _submit(client, "sdfg")
            status = _wait_for(client, created["research_id"])
            resp = client.get(f"/research/{status['research_id']}/landscape")
    assert resp.status_code == 200
    body = resp.json()
    assert body["key_papers"] == []
    assert isinstance(body["themes"], list)


# --------------------------------------------------------------------------
# Architecture graph and figure metadata
# --------------------------------------------------------------------------


def _graph_insight_events() -> list:
    """One insight carrying a figure-backed architecture graph."""
    from research_agent.models.schemas import (
        ArchitectureEdge,
        ArchitectureGraph,
        ArchitectureNode,
        ArchitectureRelationship,
        ArchitectureTypology,
        EvidenceSourceType,
        VerificationStatus,
    )

    insight = PaperInsight(
        paper_id="1706.03762",
        title="Attention Is All You Need",
        problem="p",
        research_question="q",
        key_idea="i",
        method="m",
        architecture="a",
        paper_role=PaperRole.FOUNDATIONAL,
        architecture_graph=ArchitectureGraph(
            type="encoder-decoder transformer",
            groups=["Encoder"],
            partial=True,
            notes=["the paper does not state every connection"],
            nodes=[
                ArchitectureNode(
                    id="enc",
                    name="Encoder",
                    typology=ArchitectureTypology.ENCODER,
                    group="Encoder",
                    repeat_count=6,
                    source_type=EvidenceSourceType.FULL_TEXT,
                    verification_status=VerificationStatus.TEXT_SUPPORTED,
                    quote="The encoder is composed",
                ),
                ArchitectureNode(
                    id="ffn",
                    name="Feed Forward",
                    typology=ArchitectureTypology.FEEDFORWARD,
                    source_type=EvidenceSourceType.FIGURE_OCR,
                    verification_status=VerificationStatus.COMPONENT_VERIFIED,
                    quote="Feed Forward",
                    figure_id="figure_1",
                    page=3,
                ),
            ],
            edges=[
                ArchitectureEdge(
                    id="enc__contains__ffn",
                    source="enc",
                    target="ffn",
                    relationship=ArchitectureRelationship.CONTAINS,
                    verification_status=VerificationStatus.TEXT_SUPPORTED,
                    quote="Each layer has two sub-layers.",
                )
            ],
        ),
    )
    paper = PaperMetadata(paper_id="1706.03762", title="Attention Is All You Need")
    return [
        ("extract", {"paper_insights": [insight]}),
        ("select", {"selected_papers": [paper]}),
    ]


def test_insights_endpoint_exposes_the_architecture_graph():
    app = create_app()
    with (
        patch("research_agent.api.app.build_graph", return_value=_FakeGraph(_graph_insight_events())),
        TestClient(app) as client,
    ):
        research_id = client.post("/research", json={"topic": "attention"}).json()["research_id"]
        _wait_for(client, research_id)
        resp = client.get(f"/research/{research_id}/insights")
    assert resp.status_code == 200
    graph = resp.json()["insights"][0]["architecture_graph"]
    assert graph["type"] == "encoder-decoder transformer"
    assert graph["partial"] is True
    assert graph["groups"] == ["Encoder"]
    assert [n["id"] for n in graph["nodes"]] == ["enc", "ffn"]
    ffn = next(n for n in graph["nodes"] if n["id"] == "ffn")
    # The evidence panel needs to know a node came from a figure, and which one.
    assert ffn["source_type"] == "figure_ocr"
    assert ffn["verification_status"] == "component_verified"
    assert ffn["figure_id"] == "figure_1"
    assert next(n for n in graph["nodes"] if n["id"] == "enc")["repeat_count"] == 6
    assert graph["edges"][0]["relationship"] == "contains"
    assert graph["edges"][0]["source"] == "enc"


def test_insights_endpoint_returns_null_graph_for_paper_without_one():
    app = create_app()
    with (
        patch("research_agent.api.app.build_graph", return_value=_FakeGraph(_insights_events())),
        TestClient(app) as client,
    ):
        research_id = client.post("/research", json={"topic": "RAG"}).json()["research_id"]
        _wait_for(client, research_id)
        resp = client.get(f"/research/{research_id}/insights")
    # null, not {}: the frontend distinguishes "no graph" (fall back to prose)
    # from "an empty graph" (which would render a blank canvas as a result).
    assert resp.json()["insights"][0]["architecture_graph"] is None


def test_figures_endpoint_returns_metadata_and_ocr_text(tmp_path, monkeypatch):
    from research_agent.config.settings import settings
    from research_agent.storage import db as store

    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path / 'api.db'}")
    store.init_db()
    with store.session_scope() as session:
        store.save_figures(
            session,
            "1706.03762",
            [
                {
                    "figure_key": "figure_1",
                    "figure_number": 1,
                    "page": 3,
                    "caption": "Figure 1: The Transformer - model architecture.",
                    "source_kind": "raster",
                    "bbox": [79.0, 62.0, 528.0, 460.0],
                    "ocr_text": "Feed Forward\nAdd & Norm",
                    "ocr_status": "ok",
                },
                {
                    "figure_key": "figure_2",
                    "page": 4,
                    "caption": "Figure 2: Scaled Dot-Product Attention.",
                    "source_kind": "vector",
                    "text_text": "Linear\nScaled Dot-Product Attention",
                    "ocr_status": "skipped",
                },
            ],
            "3",
        )
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/research/any/papers/1706.03762/figures")
    assert resp.status_code == 200
    figures = resp.json()["figures"]
    assert len(figures) == 2
    assert figures[0]["figure_key"] == "figure_1"
    assert figures[0]["page"] == 3
    assert figures[0]["has_ocr"] is True
    # The OCR text is what a figure-sourced claim is verified against, so the
    # evidence panel must be able to show it.
    assert "Feed Forward" in figures[0]["ocr_text"]
    assert figures[1]["has_ocr"] is False


def test_figures_endpoint_never_returns_image_data(tmp_path, monkeypatch):
    """No figure pixels are stored, so none may be served. An `image_path` in a
    response would point at nothing and imply a feature that does not exist."""
    from research_agent.config.settings import settings
    from research_agent.storage import db as store

    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path / 'api2.db'}")
    store.init_db()
    with store.session_scope() as session:
        store.save_figures(
            session,
            "p1",
            [{"figure_key": "figure_1", "page": 1, "ocr_text": "x", "image_path": "/tmp/fig1.png"}],
            "3",
        )
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/research/any/papers/p1/figures")
    figure = resp.json()["figures"][0]
    assert "image_path" not in figure
    assert "image" not in resp.text.lower()


def test_figures_endpoint_returns_empty_for_text_only_paper(tmp_path, monkeypatch):
    from research_agent.config.settings import settings
    from research_agent.storage import db as store

    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path / 'api3.db'}")
    store.init_db()
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/research/any/papers/nothing-here/figures")
    assert resp.status_code == 200
    assert resp.json()["figures"] == []


# --------------------------------------------------------------------------
# A rate-limited or hanging arXiv must not read as a dead backend
# --------------------------------------------------------------------------


def test_rate_limited_probe_warns_instead_of_failing():
    """The user-visible failure this prevents: the proxy gave up on a 150s
    probe, reset the socket, and the UI reported "Backend unreachable: API 500"
    while the API was healthy. Now the run starts and says why it may be thin."""
    app = create_app()
    with patch(
        "research_agent.api.app.probe_exact_paper_match",
        AsyncMock(return_value=ExactMatchProbe(None, rate_limited=True)),
    ), patch(
        "research_agent.api.app.build_graph", return_value=_FakeGraph(_completed_events())
    ):
        client = TestClient(app)
        with client:
            created = _submit(client, "dense retrieval reranking")
    warning = created["warning"]
    assert warning is not None and "rate limiting" in warning
    assert created["run_mode"] == "field"


def test_timed_out_probe_warns_and_still_runs():
    app = create_app()
    with patch(
        "research_agent.api.app.probe_exact_paper_match",
        AsyncMock(return_value=ExactMatchProbe(None, timed_out=True)),
    ), patch(
        "research_agent.api.app.build_graph", return_value=_FakeGraph(_completed_events())
    ):
        client = TestClient(app)
        with client:
            created = _submit(client, "dense retrieval reranking")
    assert "did not answer" in created["warning"]
    assert created["status"] in ("queued", "running", "completed")


def test_clean_probe_reports_no_warning():
    app = create_app()
    with patch(
        "research_agent.api.app.probe_exact_paper_match",
        AsyncMock(return_value=ExactMatchProbe(None)),
    ), patch(
        "research_agent.api.app.build_graph", return_value=_FakeGraph(_completed_events())
    ):
        client = TestClient(app)
        with client:
            created = _submit(client, "a normal field topic")
    assert created["warning"] is None


# --------------------------------------------------------------------------
# Provenance in the payload: the UI needs to know what to distrust
# --------------------------------------------------------------------------


def _insight_with_graph(nodes) -> PaperInsight:
    from research_agent.models.schemas import ArchitectureGraph

    insight = PaperInsight(
        paper_id="1706.03762",
        title="Attention Is All You Need",
        problem="p",
        research_question="q",
    )
    insight.architecture_graph = ArchitectureGraph(nodes=nodes, edges=[])
    return insight


def test_insight_payload_names_the_vision_only_nodes():
    """The frontend cannot re-derive which claims rest on a vision read, so the
    risky ones are named for it."""
    from research_agent.api.app import _dump_insight
    from research_agent.models.schemas import (
        ArchitectureNode,
        VerificationSource,
    )

    insight = _insight_with_graph(
        [
            ArchitectureNode(
                id="ff",
                name="Feed Forward",
                verified_via=VerificationSource.FIGURE_VISION,
            ),
            ArchitectureNode(
                id="enc", name="Encoder", verified_via=VerificationSource.PAPER_TEXT
            ),
        ]
    )

    data = _dump_insight(insight, None)

    assert data["vision_only_nodes"] == ["Feed Forward"]
    # Each node also carries its own source, so the UI can label the rest.
    node = next(n for n in data["architecture_graph"]["nodes"] if n["id"] == "ff")
    assert node["verified_via"] == "figure_vision"


def test_insight_payload_reports_no_vision_only_nodes_when_there_are_none():
    from research_agent.api.app import _dump_insight
    from research_agent.models.schemas import (
        ArchitectureNode,
        VerificationSource,
    )

    insight = _insight_with_graph(
        [ArchitectureNode(id="enc", name="Encoder", verified_via=VerificationSource.FIGURE_OCR)]
    )

    assert _dump_insight(insight, None)["vision_only_nodes"] == []


def test_insight_payload_without_a_graph_reports_an_empty_risk_set():
    from research_agent.api.app import _dump_insight

    insight = PaperInsight(
        paper_id="x", title="A paper", problem="p", research_question="q"
    )
    assert insight.architecture_graph is None

    assert _dump_insight(insight, None)["vision_only_nodes"] == []


# --- Provider throttle + stage timing visibility (Phase 0) -----------------
#
# A cold run can spend minutes asleep in the LLM client's token bucket. Without
# these fields the UI cannot tell that wait from a hang, and the operator has
# no way to learn where a run's wall clock actually went.


def test_health_reports_throttle_wait_separately_from_degraded(monkeypatch):
    """Throttling must be reported as its own signal.

    ``llm_wait_s`` and ``llm_degraded`` answer different questions: one says
    "slow", the other says "broken". A minute-level token-budget wait is
    transient and the run is healthy, so folding them together would report a
    working run as a failed one.
    """
    from research_agent.llm import client as llm_client
    from research_agent.llm.client import _note_throttle_wait, reset_token_bucket_stats

    reset_token_bucket_stats()
    clock = _AdvancingClock()
    monkeypatch.setattr(llm_client, "time", clock)
    app = create_app()
    with TestClient(app) as client:
        body = client.get("/health").json()
        assert body["llm_wait_s"] == 0.0
        assert body["llm_wait_calls"] == 0
        assert body["llm_degraded"] is False

        # A real throttle increments the paced-call counter AND opens a union
        # wait interval; llm_wait_s reads the union (wall-clock-shaped).
        _note_throttle_wait(47.5)
        handle = llm_client.begin_throttle_wait()
        clock.advance(47.5)
        llm_client.end_throttle_wait(handle)
        body = client.get("/health").json()
        assert body["llm_wait_s"] == pytest.approx(47.5)
        assert body["llm_wait_calls"] == 1
        # The wait is visible; the run is still not degraded.
        assert body["llm_degraded"] is False
    reset_token_bucket_stats()


def test_job_status_exposes_llm_wait_s(monkeypatch):
    from research_agent.llm import client as llm_client
    from research_agent.llm.client import _note_throttle_wait, reset_token_bucket_stats
    from research_agent.storage.db import reset_current_run_id, set_current_run_id

    reset_token_bucket_stats()
    clock = _AdvancingClock()
    monkeypatch.setattr(llm_client, "time", clock)
    app = create_app()
    with (
        patch(
            "research_agent.api.app.build_graph",
            return_value=_FakeGraph(events=_completed_events()),
        ),
        TestClient(app) as client,
    ):
        research_id = client.post("/research", json={"topic": "RAG"}).json()["research_id"]
        _wait_for(client, research_id)

        # Attribute a throttle to this run the way a real one inside the graph
        # would: the paced-call counter plus a union interval under this run id.
        token = set_current_run_id(research_id)
        try:
            _note_throttle_wait(12.0)
            handle = llm_client.begin_throttle_wait()
            clock.advance(12.0)
            llm_client.end_throttle_wait(handle)
        finally:
            reset_current_run_id(token)

        body = client.get(f"/research/{research_id}").json()
        assert body["llm_wait_s"] == pytest.approx(12.0)
        # A throttle must never masquerade as a degraded run.
        assert body["run_metadata"].get("llm_degraded") is not True
    reset_token_bucket_stats()


def test_job_status_reports_zero_wait_before_any_throttle():
    """A run that never throttled must report 0.0 rather than omit the field,
    so the UI can render the state unconditionally."""
    app = create_app()
    with (
        patch(
            "research_agent.api.app.build_graph",
            return_value=_FakeGraph(events=_completed_events()),
        ),
        TestClient(app) as client,
    ):
        research_id = client.post("/research", json={"topic": "RAG"}).json()["research_id"]
        _wait_for(client, research_id)
        body = client.get(f"/research/{research_id}").json()
        assert "llm_wait_s" in body
        assert body["llm_wait_s"] == pytest.approx(0.0)


def test_probe_timing_is_merged_into_run_metadata():
    """The exact-match probe runs before the run id exists, so it is measured
    separately and folded in afterwards. It must land in stage_ms rather than
    being dropped, or the slowest part of submission stays invisible."""
    from research_agent.api.app import _merge_probe_timing

    meta = {"stage_ms": {"expand": 120}, "stage_count": {"expand": 1}}
    _merge_probe_timing(meta, 800.0)

    assert meta["stage_ms"]["probe"] == 800
    assert meta["stage_ms"]["expand"] == 120  # unrelated stages preserved
    assert meta["stage_count"]["probe"] == 1


def test_probe_timing_merge_is_additive_and_optional():
    from research_agent.api.app import _merge_probe_timing

    meta: dict = {}
    _merge_probe_timing(meta, None)
    assert meta == {}, "a run with no probe (field mode) must gain no fake probe time"

    _merge_probe_timing(meta, 100.0)
    _merge_probe_timing(meta, 50.0)
    assert meta["stage_ms"]["probe"] == 150


async def test_landscape_node_attaches_timings_to_run_metadata():
    """The timings must reach run_metadata, which is what the API serves."""
    from research_agent.storage.db import reset_current_run_id, set_current_run_id
    from research_agent.utils import timing
    from research_agent.workflows.nodes import landscape_node

    timing.reset()
    token = set_current_run_id("run-timing-test")
    try:
        timing.record("pdf_parse", 2.0)
        timing.record_paper("extract", "p1", 30.0)
        state = {
            "topic": "RAG",
            "run_id": "run-timing-test",
            "paper_insights": [
                PaperInsight(
                    paper_id="p1",
                    title="Paper One",
                    year=2023,
                    problem="p",
                    research_question="q",
                    key_idea="k",
                    method="m",
                    architecture="a",
                )
            ],
            "selected_papers": [],
            "run_metadata": {},
        }
        out = await landscape_node(state)
    finally:
        reset_current_run_id(token)
        timing.reset()

    meta = out["run_metadata"]
    assert meta["stage_ms"]["pdf_parse"] == 2000
    assert meta["stage_ms_by_paper"]["extract"]["p1"] == 30000
    assert "token_bucket_wait_ms" in meta


def test_failed_run_still_reports_stage_timings():
    """A run that dies mid-pipeline must still show where its time went.

    This is the case that matters most: the failure handler runs outside the
    graph's ``_bound_to_run``, so nothing binds the run id for it. It has to
    name the run explicitly or it reads the UNATTRIBUTED bucket and reports
    nothing at all, which is exactly when someone needs the numbers.
    """
    from research_agent.storage.db import reset_current_run_id, set_current_run_id
    from research_agent.utils import timing

    class ExplodingGraph:
        async def astream(self, state):
            token = set_current_run_id(state["run_id"])
            try:
                timing.record("expand", 1.5)
                timing.record("arxiv_backoff_wait", 61.0)
                timing.record_paper("extract", "p1", 30.0)
                timing.record_paper("extract", "p2", 12.5)
            finally:
                reset_current_run_id(token)
            raise RuntimeError("kaboom")
            yield  # makes this an async generator, like the compiled LangGraph

    timing.reset()
    app = create_app()
    with (
        patch("research_agent.api.app.build_graph", return_value=ExplodingGraph()),
        TestClient(app) as client,
    ):
        research_id = client.post("/research", json={"topic": "RAG"}).json()["research_id"]
        body = None
        for _ in range(80):
            body = client.get(f"/research/{research_id}").json()
            if body["status"] in ("completed", "failed"):
                break

    assert body["status"] == "failed"
    assert body["error"] == "kaboom"
    meta = body["run_metadata"]
    # Recorded before the crash, and attributed to the run that crashed.
    assert meta["stage_ms"]["arxiv_backoff_wait"] == 61000
    assert meta["stage_ms"]["expand"] == 1500
    # Cumulative plus per-paper, so "2 papers, one slow" is distinguishable.
    assert meta["stage_ms"]["extract"] == 42500
    assert meta["stage_count"]["extract"] == 2
    assert meta["stage_ms_by_paper"]["extract"] == {"p1": 30000, "p2": 12500}
    assert "token_bucket_wait_ms" in meta
    # Nothing leaked into the unattributed bucket, so the flag is absent.
    # (It only appears when an unattributed timing actually exists.)
    assert "timing_unattributed" not in timing.snapshot()
