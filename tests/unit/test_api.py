"""Unit tests for the FastAPI jobs API (run_research mocked)."""

import time
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from research_agent.api.app import create_app


def _final_state() -> dict:
    return {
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
        "run_metadata": {"raw_count": 10, "candidate_count": 8, "failed_papers": ["bad-id"]},
    }


def _wait_for(client: TestClient, research_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/research/{research_id}")
        assert resp.status_code == 200
        if resp.json()["status"] == "completed":
            return resp.json()
        time.sleep(0.05)
    raise AssertionError("job did not complete in time")


def test_submit_and_poll_to_completed():
    app = create_app()
    with (
        patch("research_agent.api.app.run_research", AsyncMock(return_value=_final_state())),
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


def test_landscape_before_completion_returns_409():
    app = create_app()

    async def never_resolves(*args, **kwargs):
        import asyncio

        await asyncio.sleep(30)
        return _final_state()

    with (
        patch("research_agent.api.app.run_research", side_effect=never_resolves),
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


def test_empty_topic_rejected():
    app = create_app()
    with TestClient(app) as client:
        assert client.post("/research", json={"topic": ""}).status_code == 422


def test_failed_job_reports_error():
    app = create_app()
    with (
        patch("research_agent.api.app.run_research", AsyncMock(side_effect=RuntimeError("boom"))),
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
