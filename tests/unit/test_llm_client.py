"""Unit tests for LLM client configuration and JSON fallback chain."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from openai import BadRequestError, RateLimitError

from research_agent.llm.client import (
    LLMClient,
    LLMDegradedError,
    reset_llm_availability,
)


def _response(content: str | None) -> MagicMock:
    message = MagicMock()
    message.content = content
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]
    return response


def _client_with(side_effects: list) -> LLMClient:
    client = LLMClient(model="test-model")
    client.client = MagicMock()
    client.client.chat.completions.create = AsyncMock(side_effect=side_effects)
    return client


def _bad_request() -> BadRequestError:
    response = MagicMock()
    response.status_code = 400
    return BadRequestError("unsupported response_format", response=response, body=None)


def test_llm_client_defaults():
    # Hermetic: explicit model so a developer's .env model can't leak in.
    client = LLMClient(model="llama-3.3-70b-versatile")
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


@pytest.mark.asyncio
async def test_complete_json_schema_mode_first():
    client = _client_with([_response('{"a": 1}')])
    result = await client.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    assert result == {"a": 1}
    _, kwargs = client.client.chat.completions.create.call_args
    assert kwargs["response_format"]["type"] == "json_schema"


@pytest.mark.asyncio
async def test_complete_json_falls_back_to_json_object():
    client = _client_with([_bad_request(), _response('{"a": 2}')])
    result = await client.complete_json(
        [{"role": "user", "content": "hi"}], {"type": "object"}, retries=1
    )
    assert result == {"a": 2}
    calls = client.client.chat.completions.create.call_args_list
    assert calls[1].kwargs["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_complete_json_falls_back_to_raw_text():
    raw = 'Here you go: {"a": 3, "b": [1, 2]} hope that helps'
    client = _client_with([_bad_request(), _bad_request(), _response(raw)])
    result = await client.complete_json(
        [{"role": "user", "content": "hi"}], {"type": "object"}, retries=1
    )
    assert result == {"a": 3, "b": [1, 2]}


@pytest.mark.asyncio
async def test_complete_json_total_failure_names_model():
    client = _client_with([_bad_request()] * 3)
    with pytest.raises(RuntimeError, match="test-model"):
        await client.complete_json(
            [{"role": "user", "content": "hi"}], {"type": "object"}, retries=1
        )


def test_client_configures_request_timeout():
    client = LLMClient(model="test-model", api_key="key")
    assert LLMClient.REQUEST_TIMEOUT == 60.0
    assert float(client.client.timeout) == 60.0


@pytest.mark.asyncio
async def test_complete_json_passes_timeout_per_call():
    client = _client_with([_response('{"a": 1}')])
    await client.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    _, kwargs = client.client.chat.completions.create.call_args
    assert kwargs["timeout"] == LLMClient.REQUEST_TIMEOUT


def _rate_limit(message: str) -> RateLimitError:
    response = MagicMock()
    response.status_code = 429
    return RateLimitError(message, response=response, body=None)


@pytest.mark.asyncio
async def test_quota_exhaustion_degrades_and_fails_fast():
    # A terminal "tokens per day" capacity error must flip the run into
    # degraded mode so later LLM calls fail instantly instead of retrying.
    client = _client_with([_rate_limit("Rate limit ... tokens per day (TPD): Limit 200000")])
    with pytest.raises(LLMDegradedError):
        await client.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    assert client.client.chat.completions.create.call_count == 1

    # Even a fresh client is guarded while degraded: zero extra API calls.
    client2 = _client_with([_response('{"a": 1}')])
    with pytest.raises(LLMDegradedError):
        await client2.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    assert client2.client.chat.completions.create.call_count == 0


@pytest.mark.asyncio
async def test_transient_rate_limit_streak_degrades():
    minute_limit = _rate_limit("Rate limit reached ... output tokens per minute (OTPM)")
    client = _client_with([minute_limit, minute_limit])
    with pytest.raises(LLMDegradedError):
        await client.complete_json(
            [{"role": "user", "content": "hi"}], {"type": "object"}, retries=1
        )
    # Two consecutive transient rate limits flip degraded (schema + object).
    assert client.client.chat.completions.create.call_count == 2


@pytest.mark.asyncio
async def test_transient_rate_limit_recovers_between_calls():
    # A single OTPM blip (then success) should NOT flip degraded.
    client = _client_with([_rate_limit("output tokens per minute"), _response('{"a": 1}')])
    result = await client.complete_json(
        [{"role": "user", "content": "hi"}], {"type": "object"}, retries=1
    )
    assert result == {"a": 1}


@pytest.mark.asyncio
async def test_reset_restores_availability():
    client = _client_with([_rate_limit("tokens per day (TPD)")])
    with pytest.raises(LLMDegradedError):
        await client.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})

    reset_llm_availability()
    client2 = _client_with([_response('{"a": 1}')])
    result = await client2.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    assert result == {"a": 1}
