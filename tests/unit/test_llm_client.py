"""Unit tests for LLM client configuration."""

from research_agent.llm.client import LLMClient


def test_llm_client_defaults():
    client = LLMClient()
    assert client.model == "llama-3.3-70b-versatile"


def test_llm_client_custom_model():
    client = LLMClient(model="test-model")
    assert client.model == "test-model"


def test_llm_client_kwargs():
    from research_agent.config.settings import Settings

    s = Settings(LLM_MODEL="test-model", LLM_BASE_URL="http://localhost:8080/v1")
    assert s.LLM_MODEL == "test-model"
    assert s.LLM_BASE_URL == "http://localhost:8080/v1"
    assert s.llm_client_kwargs["model"] == "test-model"
    assert s.llm_client_kwargs["base_url"] == "http://localhost:8080/v1"
