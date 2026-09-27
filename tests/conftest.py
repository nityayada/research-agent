"""Shared test fixtures."""

import pytest

from research_agent.llm.client import reset_llm_availability


@pytest.fixture(autouse=True)
def _reset_llm_availability():
    """The LLM quota circuit breaker is process-wide; reset it before every
    test so a degrading test can't leak into (or break) unrelated ones."""
    reset_llm_availability()
    yield
    reset_llm_availability()