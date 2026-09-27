"""Unit tests for the LLM router (provider chain + failure taxonomy)."""

import httpx
import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    RateLimitError,
)

from research_agent.llm.router import (
    LLMAllModelsFailed,
    LLMRouter,
    ProviderSpec,
    classify_failure,
    get_router,
    reset_router,
)
from research_agent.models.schemas import FailureCategory


def _resp(status: int, text: str = "") -> httpx.Response:
    req = httpx.Request("POST", "https://provider/v1/chat/completions")
    return httpx.Response(status, request=req, text=text)


def _rate_limit(msg: str = "Rate limit reached") -> RateLimitError:
    return RateLimitError(msg, response=_resp(429, msg), body=None)


def _quota_exhausted() -> RateLimitError:
    msg = "Rate limit reached for model; tokens per day exceeded. Try again in 48m"
    return RateLimitError(msg, response=_resp(429, msg), body=None)


def _bad_request(msg: str = "Bad request") -> BadRequestError:
    return BadRequestError(msg, response=_resp(400, msg), body=None)


def test_classify_failure_taxonomy():
    assert classify_failure(_quota_exhausted()) == FailureCategory.QUOTA_EXHAUSTED
    assert classify_failure(_rate_limit()) == FailureCategory.RATE_LIMITED
    assert (
        classify_failure(AuthenticationError("bad key", response=_resp(401), body=None))
        == FailureCategory.AUTH_OR_CONFIG
    )
    assert (
        classify_failure(NotFoundError("no such model", response=_resp(404), body=None))
        == FailureCategory.RETIRED_MODEL
    )
    assert (
        classify_failure(_bad_request("model alinéa has been decommissioned"))
        == FailureCategory.RETIRED_MODEL
    )
    assert (
        classify_failure(_bad_request("This model's maximum context length is 8192"))
        == FailureCategory.CONTEXT_LENGTH
    )
    assert classify_failure(_bad_request("unsupported response_format")) == (
        FailureCategory.INVALID_RESPONSE
    )
    assert (
        classify_failure(ValueError("LLM returned no JSON object"))
        == FailureCategory.MALFORMED_JSON
    )
    assert classify_failure(APITimeoutError(request=_resp(200).request)) == FailureCategory.TIMEOUT
    assert (
        classify_failure(APIConnectionError(request=_resp(200).request))
        == FailureCategory.PROVIDER_UNAVAILABLE
    )
    assert classify_failure(RuntimeError("weird")) == FailureCategory.UNKNOWN


def _fake_router(behaviors: dict[str, list], **kwargs):
    """behaviors: model -> list of results-or-exceptions, consumed in order."""
    calls: list[str] = []

    def factory(spec, model):
        queue = list(behaviors.get(model, [{"ok": True}]))

        async def fake_complete_json(*args, **kwargs):
            calls.append(model)
            behavior = queue.pop(0) if queue else {"ok": True}
            if isinstance(behavior, Exception):
                raise behavior
            return behavior

        from unittest.mock import AsyncMock

        mock = AsyncMock()
        mock.complete_json = fake_complete_json
        return mock

    providers = [ProviderSpec("groq", "https://x", "key", list(behaviors))]
    return LLMRouter(providers=providers, client_factory=factory, **kwargs), calls


@pytest.mark.asyncio
async def test_quota_exhaustion_fails_over_immediately_no_retry():
    router, calls = _fake_router({"primary": [_quota_exhausted()], "fallback": [{"data": 1}]})
    result, prov = await router.complete_json([{"role": "user", "content": "hi"}], {})
    assert result == {"data": 1}
    assert prov["provider"] == "groq" and prov["model"] == "fallback"
    assert prov["attempts"] == 1
    assert calls == ["primary", "fallback"]  # primary tried exactly once


@pytest.mark.asyncio
async def test_retired_model_skipped_without_retry():
    router, calls = _fake_router(
        {"dead": [_bad_request("model X has been decommissioned")], "live": [{"ok": 1}]}
    )
    _result, prov = await router.complete_json([], {})
    assert prov["model"] == "live"
    assert calls == ["dead", "live"]


@pytest.mark.asyncio
async def test_transient_rate_limit_retries_then_moves_on(monkeypatch):

    async def no_sleep(_delay):
        return None

    monkeypatch.setattr("research_agent.llm.router.asyncio.sleep", no_sleep)
    router, calls = _fake_router(
        {"flaky": [_rate_limit(), _rate_limit()], "steady": [{"ok": 1}]},
        max_transient_retries=1,
    )
    _result, prov = await router.complete_json([], {})
    assert prov["model"] == "steady"
    assert calls == ["flaky", "flaky", "steady"]


@pytest.mark.asyncio
async def test_malformed_json_moves_on_without_same_model_retry():
    router, calls = _fake_router(
        {"m1": [ValueError("LLM returned no JSON object")], "m2": [{"ok": 1}]}
    )
    _result, prov = await router.complete_json([], {})
    assert prov["model"] == "m2"
    assert calls == ["m1", "m2"]


@pytest.mark.asyncio
async def test_context_overflow_shrinks_once_same_model():
    seen_messages: list = []

    def factory(spec, model):
        from unittest.mock import AsyncMock

        mock = AsyncMock()
        state = {"n": 0}

        async def fake(messages, *args, **kwargs):
            seen_messages.append(messages)
            state["n"] += 1
            if state["n"] == 1:
                raise _bad_request("maximum context length exceeded")
            return {"ok": "shrunk"}

        mock.complete_json = fake
        return mock

    router = LLMRouter(
        providers=[ProviderSpec("groq", "https://x", "key", ["m"])],
        client_factory=factory,
    )
    result, prov = await router.complete_json(
        [{"role": "user", "content": "LONG"}],
        {},
        on_context_length=lambda msgs: [{"role": "user", "content": "SHORT"}],
    )
    assert result == {"ok": "shrunk"}
    assert prov["attempts"] == 2
    assert seen_messages[1] == [{"role": "user", "content": "SHORT"}]


@pytest.mark.asyncio
async def test_all_models_fail_raises_with_attempt_log():
    router, _ = _fake_router(
        {"m1": [_quota_exhausted()], "m2": [_rate_limit()]}, max_transient_retries=0
    )
    with pytest.raises(LLMAllModelsFailed) as exc_info:
        await router.complete_json([], {})
    categories = [a["category"] for a in exc_info.value.attempts]
    assert categories == ["quota_exhausted", "rate_limited"]


@pytest.mark.asyncio
async def test_pinned_repair_call_stays_on_one_model():
    router, calls = _fake_router({"m1": [{"fixed": 1}], "m2": [{"wrong": 1}]})
    result, _prov = await router.complete_json([], {}, pinned=("groq", "m1"))
    assert result == {"fixed": 1}
    assert calls == ["m1"]


@pytest.mark.asyncio
async def test_no_configured_providers_fails_fast():
    router = LLMRouter(providers=[ProviderSpec("groq", "", None, [])])
    with pytest.raises(LLMAllModelsFailed):
        await router.complete_json([], {})


def test_router_singleton_reset():
    router = get_router()
    router._ineligible.add(("groq", "whatever"))
    reset_router()
    assert ("groq", "whatever") not in get_router()._ineligible
