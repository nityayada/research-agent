"""Unit tests for the FastAPI jobs API (graph streaming mocked)."""

import asyncio
import time
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from research_agent.api.app import create_app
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
