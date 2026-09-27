"""Unit tests for LLM client configuration and JSON fallback chain."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import BadRequestError, RateLimitError

from research_agent.llm.client import (
    LLMClient,
    LLMDegradedError,
    check_llm_health,
    is_llm_degraded,
    last_llm_error,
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


def _terminal_request() -> BadRequestError:
    response = MagicMock()
    response.status_code = 400
    return BadRequestError(
        "The model `llama-3.3-70b-versatile` has been decommissioned and is no "
        "longer supported. Please refer to https://console.groq.com/docs/deprecations",
        response=response,
        body=None,
    )


@pytest.mark.asyncio
async def test_terminal_model_error_degrades_after_one_call():
    # A retired model id must stop the retry storm: 1 call, immediate
    # degraded mode, and the real provider reason is remembered.
    client = _client_with([_terminal_request()])
    with pytest.raises(LLMDegradedError, match="decommissioned"):
        await client.complete_json(
            [{"role": "user", "content": "hi"}], {"type": "object"}, retries=3
        )
    assert client.client.chat.completions.create.call_count == 1
    assert is_llm_degraded()
    assert last_llm_error() is not None
    assert "decommissioned" in last_llm_error()

    # Fresh clients fail fast with zero extra API calls.
    client2 = _client_with([_response('{"a": 1}')])
    with pytest.raises(LLMDegradedError):
        await client2.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    assert client2.client.chat.completions.create.call_count == 0


@pytest.mark.asyncio
async def test_generic_bad_request_still_falls_back():
    # A plain 400 (e.g. unsupported response_format) is NOT terminal: the
    # json_object fallback must still be tried.
    client = _client_with([_bad_request(), _response('{"a": 2}')])
    result = await client.complete_json(
        [{"role": "user", "content": "hi"}], {"type": "object"}, retries=1
    )
    assert result == {"a": 2}
    assert not is_llm_degraded()


@pytest.mark.asyncio
async def test_final_failure_remembers_reason():
    # Non-terminal total failure (no quota, no retired model) still records
    # the reason so the UI can name it instead of "extraction failed".
    client = _client_with([Exception("boom"), Exception("boom"), Exception("boom")])
    with pytest.raises(RuntimeError, match="test-model"):
        await client.complete_json(
            [{"role": "user", "content": "hi"}], {"type": "object"}, retries=1
        )
    assert last_llm_error() is not None
    assert "boom" in last_llm_error()


@pytest.mark.asyncio
async def test_reasoning_effort_sent_for_supported_models():
    client = _client_with([_response('{"a": 1}')])
    client.model = "openai/gpt-oss-120b"
    await client.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    _, kwargs = client.client.chat.completions.create.call_args
    assert kwargs["extra_body"] == {"reasoning_effort": "low"}

    plain = _client_with([_response('{"a": 1}')])
    plain.model = "plain-model"
    await plain.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    _, plain_kwargs = plain.client.chat.completions.create.call_args
    assert plain_kwargs["extra_body"] is None


class _FakeModelsResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


def _fake_http_client(response: _FakeModelsResponse):
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.get = AsyncMock(return_value=response)
    return client


@pytest.mark.asyncio
async def test_check_llm_health_model_available():
    from research_agent.config.settings import settings

    payload = {"data": [{"id": settings.LLM_MODEL}, {"id": "other-model"}]}
    fake = _fake_http_client(_FakeModelsResponse(200, payload))
    with patch("httpx.AsyncClient", return_value=fake):
        ok, detail = await check_llm_health()
    assert ok is True
    assert settings.LLM_MODEL in detail


@pytest.mark.asyncio
async def test_check_llm_health_model_not_served():
    payload = {"data": [{"id": "openai/gpt-oss-120b"}]}
    fake = _fake_http_client(_FakeModelsResponse(200, payload))
    with (
        patch("httpx.AsyncClient", return_value=fake),
        patch("research_agent.llm.client.settings.LLM_MODEL", "llama-3.3-70b-versatile"),
    ):
        ok, detail = await check_llm_health()
    assert ok is False
    assert "NOT served" in detail


@pytest.mark.asyncio
async def test_check_llm_health_never_raises():
    with patch("httpx.AsyncClient", side_effect=OSError("offline")):
        ok, detail = await check_llm_health()
    assert ok is False
    assert "offline" in detail or "could not reach" in detail
