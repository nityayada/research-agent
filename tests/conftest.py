"""Shared test fixtures."""

import httpx
import pytest

from research_agent.llm.client import reset_llm_availability


@pytest.fixture(autouse=True)
def _reset_llm_availability():
    """The LLM quota circuit breaker is process-wide; reset it before every
    test so a degrading test can't leak into (or break) unrelated ones."""
    reset_llm_availability()
    yield
    reset_llm_availability()


@pytest.fixture(autouse=True)
def _no_outbound_network(monkeypatch):
    """Make any real outbound HTTP in a unit test an immediate, loud failure.

    Regression guard, not theory: four API tests once submitted real jobs
    without stubbing ``build_graph``, so the app's background task ran the
    actual pipeline against whichever LLM account the developer had configured.
    Against a metered provider that silently consumed the daily allowance --
    OpenRouter's free tier is 50 requests/day, and the entire day's budget was
    gone before a single research run finished.

    Blocked at the transport layer, not at client construction: many tests
    legitimately build an ``LLMClient``/``httpx`` client and then swap in a
    mock, so construction must keep working. ``MockTransport`` is honoured so
    tests that fake responses at the HTTP layer are unaffected.

    Known gap: the arXiv client shells out to ``curl``, which this cannot
    intercept; its tests mock ``_fetch_feed_xml`` instead.
    """
    real_async_send = httpx.AsyncClient.send
    real_sync_send = httpx.Client.send

    def _is_mock(client) -> bool:
        return isinstance(getattr(client, "_transport", None), httpx.MockTransport)

    async def guarded_async_send(self, request, **kwargs):
        if not _is_mock(self):
            raise AssertionError(
                f"unit test attempted real network I/O to {request.url}. "
                "Mock the client (or use httpx.MockTransport) instead of "
                "letting the suite call a live provider."
            )
        return await real_async_send(self, request, **kwargs)

    def guarded_sync_send(self, request, **kwargs):
        if not _is_mock(self):
            raise AssertionError(
                f"unit test attempted real network I/O to {request.url}. "
                "Mock the client (or use httpx.MockTransport) instead of "
                "letting the suite call a live provider."
            )
        return real_sync_send(self, request, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", guarded_async_send)
    monkeypatch.setattr(httpx.Client, "send", guarded_sync_send)


@pytest.fixture(autouse=True)
def _isolated_database(tmp_path_factory, monkeypatch):
    """Point every test at its own throwaway SQLite file.

    Not belt-and-braces: this store is shared process-wide state and the default
    DATABASE_URL is the developer's real data/app.db, so any test that reaches it
    without patching writes there. Adding the run-summary writer did exactly
    that — nine rows of "RAG / boom" from an API test landed in the real
    database, which is both pollution and a corrupted record of runs that never
    happened. Tests that need tables create them against this file.

    A test must not be able to damage real state just by forgetting a patch.
    """
    from research_agent.config.settings import settings

    db_path = tmp_path_factory.mktemp("store") / "test.db"
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{db_path}")


@pytest.fixture(autouse=True)
def _no_token_pacing(monkeypatch):
    """Stop the per-provider token bucket from sleeping during unit tests.

    The pacing limits are keyed on provider host, and LLMClient falls back to
    settings.LLM_BASE_URL -- so with Groq configured for real, every test client
    inherited api.groq.com and genuinely waited out the 8k tokens/min budget.
    That made the suite take minutes and tied test runtime to whichever free
    tier happened to be configured. Tests that exercise pacing re-add the host
    they need.
    """
    from research_agent.llm import client as llm_client

    monkeypatch.setattr(llm_client, "_TPM_BY_HOST", {})
    llm_client._TOKEN_BUCKETS.clear()
    yield
    llm_client._TOKEN_BUCKETS.clear()
