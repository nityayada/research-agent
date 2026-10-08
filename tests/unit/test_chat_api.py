"""API-level tests for POST /research/{id}/chat.

Uses the established pattern (seed ``app.state.jobs``) and swaps the closure's
``create_chat_service`` for a stub so the *route* contract is tested black-box:
404 unknown run, 409 unless completed, 422 blank/over-long, 429 on rate limit,
and a normal 200 answer surfacing validated citations.
"""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from research_agent.api.app import create_app
from research_agent.models.schemas import (
    ChatCitation,
    ChatResponse,
    ChatState,
    PaperInsight,
    PaperMetadata,
)


class FakeChatService:
    def __init__(self, response: ChatResponse):
        self._response = response
        self.calls: list[tuple[str, str, list]] = []

    async def chat(self, research_id, question, history, *, papers, insights):
        self.calls.append((research_id, question, list(history), papers, insights))
        return self._response


def _chat_job(status: str = "completed") -> dict:
    paper = PaperMetadata(paper_id="p1", title="Transformer", abstract="self attention")
    insight = PaperInsight(paper_id="p1", title="Transformer", key_idea="self attention")
    return {
        "research_id": "c1",
        "topic": "Transformer",
        "status": status,
        "stage": "completed" if status == "completed" else "running",
        "progress": 1.0 if status == "completed" else 0.5,
        "error": None,
        "errors": [],
        "run_metadata": {},
        "result": {
            "topic": "Transformer",
            "selected_papers": [paper],
            "paper_insights": [insight],
            "themes": [],
            "relationships": [],
            "timeline": [],
            "reading_path": [],
            "research_landscape": {"topic": "Transformer"},
            "errors": [],
            "run_metadata": {},
        },
    }


def _answered() -> ChatResponse:
    return ChatResponse(
        state=ChatState.ANSWERED,
        answer="Self attention is key [1].",
        citations=[ChatCitation(index=1, chunk_id="p1:chunk:0", paper_id="p1", title="Transformer")],
        retrieved_chunk_ids=["p1:chunk:0"],
    )


def _post(client: TestClient, research_id: str, question: str, **body):
    payload = {"question": question}
    payload.update(body)
    return client.post(f"/research/{research_id}/chat", json=payload)


def test_chat_endpoint_answers_completed_run():
    with patch("research_agent.api.app.create_chat_service", return_value=FakeChatService(_answered())):
        app = create_app()
        app.state.jobs["c1"] = _chat_job()
        client = TestClient(app)
        resp = _post(client, "c1", "how does self attention work?")
        assert resp.status_code == 200
        body = resp.json()
        assert body["state"] == "answered"
        assert body["answer"] == "Self attention is key [1]."
        assert len(body["citations"]) == 1
        assert body["citations"][0]["chunk_id"] == "p1:chunk:0"
        assert body["retrieved_chunk_ids"] == ["p1:chunk:0"]


def test_chat_endpoint_404_unknown_run():
    with patch("research_agent.api.app.create_chat_service", return_value=FakeChatService(_answered())):
        app = create_app()
        client = TestClient(app)
        resp = _post(client, "does-not-exist", "anything")
        assert resp.status_code == 404


def test_chat_endpoint_409_unless_completed():
    with patch("research_agent.api.app.create_chat_service", return_value=FakeChatService(_answered())):
        app = create_app()
        app.state.jobs["c1"] = _chat_job(status="running")
        client = TestClient(app)
        resp = _post(client, "c1", "how does self attention work?")
        assert resp.status_code == 409


def test_chat_endpoint_422_blank_and_overlong_question(monkeypatch):
    with patch("research_agent.api.app.create_chat_service", return_value=FakeChatService(_answered())):
        app = create_app()
        app.state.jobs["c1"] = _chat_job()
        client = TestClient(app)
        assert _post(client, "c1", "   ").status_code == 422
        long = "q" * 501
        assert _post(client, "c1", long).status_code == 422


def test_chat_endpoint_429_on_rate_limited_service():
    limited = ChatResponse(
        state=ChatState.UNAVAILABLE,
        reason="rate_limited",
        answer="chat is rate-limited for this run",
    )
    with patch(
        "research_agent.api.app.create_chat_service",
        return_value=FakeChatService(limited),
    ):
        app = create_app()
        app.state.jobs["c1"] = _chat_job()
        client = TestClient(app)
        resp = _post(client, "c1", "how does self attention work?")
        assert resp.status_code == 429
        body = resp.json()
        assert body["state"] == "unavailable"
        assert body["reason"] == "rate_limited"


def test_chat_endpoint_passes_run_context_to_service():
    service = FakeChatService(_answered())
    with patch("research_agent.api.app.create_chat_service", return_value=service):
        app = create_app()
        app.state.jobs["c1"] = _chat_job()
        client = TestClient(app)
        history = [{"question": "hi", "answer": "hi"}]
        resp = _post(client, "c1", "and attention?", history=history)
        assert resp.status_code == 200
    assert service.calls[0][0] == "c1"
    assert service.calls[0][1] == "and attention?"
    assert len(service.calls[0][2]) == 1
    # The run's selected papers + insights are passed through, not guessed.
    assert [p.paper_id for p in service.calls[0][3]] == ["p1"]
    assert [i.paper_id for i in service.calls[0][4]] == ["p1"]