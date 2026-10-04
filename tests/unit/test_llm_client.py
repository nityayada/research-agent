"""Unit tests for LLM client configuration and JSON fallback chain."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import BadRequestError, RateLimitError

from research_agent.llm.client import (
    _MAX_BUCKET_WAIT_S,
    _TOKEN_BUCKETS,
    LLMClient,
    LLMDegradedError,
    _estimate_tokens,
    _is_degenerate,
    _TokenBucket,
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
    # Hermetic: assert the client propagates the *configured* timeout rather
    # than a literal, so a provider that needs longer (NVIDIA's free tier
    # streams a full-text extraction for minutes) doesn't fail this test.
    from research_agent.config.settings import settings as _settings

    client = LLMClient(model="test-model", api_key="key")
    assert LLMClient.REQUEST_TIMEOUT == _settings.LLM_REQUEST_TIMEOUT
    assert float(client.client.timeout) == _settings.LLM_REQUEST_TIMEOUT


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
async def test_transient_rate_limit_streak_does_not_degrade():
    # Minute-level OTPM throttles pass within ~60s, so a streak must NOT flip
    # the run into degraded mode — the run stays healthy and the router backs
    # off. (Only the daily "tokens per day" quota is genuinely terminal.)
    minute_limit = _rate_limit("Rate limit reached ... output tokens per minute (OTPM)")
    client = _client_with([minute_limit, minute_limit, minute_limit])
    with pytest.raises(RuntimeError):
        await client.complete_json(
            [{"role": "user", "content": "hi"}], {"type": "object"}, retries=1
        )
    assert client.client.chat.completions.create.call_count == 3  # schema + object + raw
    assert not is_llm_degraded()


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


# --------------------------------------------------------------------------
# Free-text JSON extraction
#
# The last-resort path is the ONLY path for models that advertise neither
# json_schema nor json_object. The ":free" OpenRouter tiers are exactly that --
# nvidia/nemotron-3.5-lightning:free lists response_format and
# structured_outputs as unsupported -- so everything this pipeline asks for
# arrives as prose with JSON somewhere inside it.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"a": 1}', {"a": 1}),
        ('Here you go: {"a": 1} -- hope that helps', {"a": 1}),
        # A bare top-level array: the old find("{")..rfind("}") slice ran from
        # the first inner brace to the last, yielding "{...},{...}", which is
        # not JSON, so the whole response was discarded as malformed.
        ('[{"a": 1}, {"b": 2}]', [{"a": 1}, {"b": 2}]),
        ('Results:\n```json\n[{"a": 1}]\n```\nDone.', [{"a": 1}]),
        # Nested braces must not be cut short.
        ('{"claims": [{"claim": "x", "anchors": [{"paper_id": "1"}]}]}',
         {"claims": [{"claim": "x", "anchors": [{"paper_id": "1"}]}]}),
        # A brace inside a string is not a delimiter.
        ('{"claim": "uses {braces} inline"}', {"claim": "uses {braces} inline"}),
        ('{"claim": "escaped \\" quote } here"}', {"claim": 'escaped " quote } here'}),
    ],
)
def test_extract_json_payload_handles_real_model_shapes(raw, expected):
    from research_agent.llm.client import _extract_json_payload

    assert _extract_json_payload(raw) == expected


@pytest.mark.parametrize("raw", ["no json here at all", "", "not json, just prose."])
def test_extract_json_payload_reports_no_object(raw):
    from research_agent.llm.client import _extract_json_payload

    with pytest.raises(ValueError, match="no JSON object"):
        _extract_json_payload(raw)


def test_extract_json_payload_reports_truncation_rather_than_mangling_it():
    from research_agent.llm.client import _extract_json_payload

    with pytest.raises(ValueError, match="truncated"):
        _extract_json_payload('{"claims": [{"claim": "x"')


@pytest.mark.asyncio
async def test_complete_json_recovers_an_array_from_raw_text():
    client = _client_with([_bad_request(), _bad_request(), _response('Sure: [{"a": 1}] done')])
    result = await client.complete_json(
        [{"role": "user", "content": "hi"}], {"type": "array"}, retries=1
    )
    assert result == [{"a": 1}]


def _no_response_format() -> BadRequestError:
    """What OpenRouter returns for a `:free` model asked for response_format."""
    response = MagicMock()
    response.status_code = 400
    return BadRequestError(
        "This model does not support response_format", response=response, body=None
    )


@pytest.fixture(autouse=True)
def _clear_format_capability_cache():
    from research_agent.llm import client as client_mod

    client_mod._NO_RESPONSE_FORMAT.clear()
    yield
    client_mod._NO_RESPONSE_FORMAT.clear()


@pytest.mark.asyncio
async def test_unsupported_response_format_model_costs_one_request_per_call():
    """The `:free` tiers reject response_format, and the daily free allowance
    is 50 requests, so six rejected 400s per call would eat the whole day."""
    client = _client_with([_no_response_format(), _response('{"a": 1}')])
    result = await client.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    assert result == {"a": 1}
    calls = client.client.chat.completions.create.call_args_list
    assert len(calls) == 2  # one rejected probe, then raw
    # The probe and the retry both go out; nothing loops x3 x2.
    assert "response_format" in calls[0].kwargs


@pytest.mark.asyncio
async def test_response_format_is_not_retried_once_the_model_is_known_to_reject_it():
    client = _client_with([_no_response_format(), _response('{"a": 1}')])
    await client.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    client.client.chat.completions.create.reset_mock()
    client.client.chat.completions.create.side_effect = [_response('{"a": 2}')]

    result = await client.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    assert result == {"a": 2}
    calls = client.client.chat.completions.create.call_args_list
    assert len(calls) == 1  # straight to raw, no wasted probe
    assert "response_format" not in calls[0].kwargs


@pytest.mark.asyncio
async def test_raw_extraction_is_retried_for_models_without_structured_output():
    client = _client_with([_no_response_format(), ValueError("no JSON object"), _response('{"a": 3}')])
    result = await client.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    assert result == {"a": 3}


@pytest.mark.asyncio
async def test_a_schema_complaint_does_not_disable_structured_output():
    """Only a refusal *of the parameter* may disable it -- not any 400 that
    happens to mention response_format."""
    response = MagicMock()
    response.status_code = 400
    client = _client_with(
        [
            BadRequestError(
                "response_format schema validation failed: missing 'claims'",
                response=response,
                body=None,
            ),
            _response('{"claims": []}'),
        ]
    )
    result = await client.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    assert result == {"claims": []}
    client.client.chat.completions.create.reset_mock()
    client.client.chat.completions.create.side_effect = [_response('{"claims": [1]}')]
    await client.complete_json([{"role": "user", "content": "hi"}], {"type": "object"})
    assert "response_format" in client.client.chat.completions.create.call_args_list[0].kwargs


def test_response_format_rejection_needs_both_a_parameter_and_a_refusal():
    from research_agent.llm.client import is_response_format_unsupported

    assert is_response_format_unsupported(_no_response_format())
    assert not is_response_format_unsupported(ValueError("upstream connect error"))


def test_nemotron_requests_disable_thinking():
    """Reasoning on burns the budget and returns an empty content, which the
    client reports as "no JSON object" despite an HTTP 200."""
    client = LLMClient(model="nvidia/nemotron-3.5-lightning-30b-a3b")
    assert client._extra_body() == {"chat_template_kwargs": {"enable_thinking": False}}


def test_extra_body_omits_neither_param_when_both_apply():
    client = LLMClient(model="qwen/qwen3-nemotron-reasoning", reasoning_effort="low")
    body = client._extra_body()
    assert body["reasoning_effort"] == "low"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_extra_body_stays_empty_for_a_plain_model():
    client = LLMClient(model="meta/llama-3.1-8b-instruct", reasoning_effort="low")
    assert client._extra_body() is None


@pytest.mark.asyncio
async def test_nemotron_call_sends_enable_thinking_false():
    client = _client_with([_response('{"a": 1}')])
    client.model = "nvidia/nemotron-3.5-lightning-30b-a3b"
    await client.complete_json([{"role": "user", "content": "hi"}], {"type": "object"}, retries=1)
    kwargs = client.client.chat.completions.create.call_args_list[0].kwargs
    assert kwargs["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


# --- Degenerate-output guard -------------------------------------------
# Regression: the relationships stage returned zero relationships for a whole
# live run because the model emitted `ellsellsells...`. It parsed as JSON, every
# field then failed grounding, and the stage reported "nothing found" instead
# of a model failure -- so the router never fell through to the next model.

_LEGIT_PAYLOAD = json.dumps(
    {
        "relationships": [
            {
                "source": f"2501.154{i}",
                "relation": "extends",
                "target": f"2510.139{i}",
                "evidence": [
                    {
                        "paper_id": f"2501.154{i}",
                        "quote": "we propose a hierarchical retrieval interface",
                    }
                ],
            }
            for i in range(8)
        ]
    }
)
_THEMES_PAYLOAD = json.dumps(
    {
        "themes": [
            {
                "theme": f"Theme {i} of agentic retrieval",
                "description": "papers studying hierarchical interfaces and routing",
                "concepts": ["a", "b", "c"],
                "papers": [f"2501.154{i}"],
            }
            for i in range(6)
        ]
    }
)


@pytest.mark.parametrize(
    "payload",
    [_LEGIT_PAYLOAD, _THEMES_PAYLOAD, "the retrieval interface is hierarchical and the agent decides"],
)
def test_legitimate_structured_output_is_not_flagged_as_degenerate(payload):
    assert _is_degenerate(payload) is False


def test_observed_ellsells_loop_is_degenerate():
    assert (
        _is_degenerate(
            "relationships: dropped ellsellsellsells whereells where,ellsellsellsellsellsellsells "
            "deepellsellsellsells fromellsellsellsellsellsellsells deepellsellsellsells"
        )
        is True
    )


def test_repeated_analysis_channel_leak_is_degenerate():
    assert _is_degenerate("elsellsellsellsels " * 20) is True


def test_short_repetitive_text_is_not_judged_degenerate():
    # Too little text to distinguish a loop from a legitimate short field.
    assert _is_degenerate("a a a a a a a a a a a a") is False


@pytest.mark.asyncio
async def test_degenerate_content_raises_before_it_reaches_the_validator():
    # Always degenerate: one attempt walks the whole chain (json_schema,
    # json_object, raw extraction) and every rung must reject it.
    degenerate = _response('{"relationships": [' + "elsellsellsells " * 40)
    client = LLMClient(model="test-model")
    client.client = MagicMock()
    client.client.chat.completions.create = AsyncMock(return_value=degenerate)
    # Wrapped by complete_json's terminal raise, which is the exception the
    # router classifies and uses to fall through to the next model.
    with pytest.raises(RuntimeError, match="degenerate"):
        await client.complete_json(
            [{"role": "user", "content": "hi"}], {"type": "object"}, retries=1
        )


# --- Per-provider token pacing ------------------------------------------
# Groq's free tier is 8,000 tokens/min (from the x-ratelimit-* headers) and one
# extraction costs ~7.5k, so the 12-paper pool must not be fired in parallel.

def test_token_bucket_paces_once_the_budget_is_spent():
    bucket = _TokenBucket(capacity=8_000)
    assert bucket.reserve(4_000) == 0.0
    wait = bucket.reserve(8_000)
    assert wait > 0.0, "a call over the remaining budget must be paced"


def test_token_bucket_wait_is_bounded():
    bucket = _TokenBucket(capacity=8_000)
    wait = bucket.reserve(10_000_000)
    assert 0.0 < wait <= _MAX_BUCKET_WAIT_S


def test_token_bucket_refills_over_time():
    bucket = _TokenBucket(capacity=8_000)
    bucket.reserve(8_000)
    bucket.updated -= 60.0  # a full minute of refill
    bucket.refill()
    assert bucket.available == pytest.approx(8_000)


@pytest.mark.asyncio
async def test_throttle_is_a_noop_for_unmetered_providers():
    client = LLMClient(model="test-model", base_url="https://api.openai.com/v1")
    await client._throttle([{"role": "user", "content": "x" * 10_000}], 8192)


@pytest.mark.asyncio
async def test_throttle_paces_calls_against_groqs_ceiling(monkeypatch):
    from research_agent.llm import client as llm_client

    monkeypatch.setattr(llm_client, "_TPM_BY_HOST", {"api.groq.com": 8_000})
    llm_client._TOKEN_BUCKETS.clear()
    client = LLMClient(model="test-model", base_url="https://api.groq.com/openai/v1")
    big = [{"role": "user", "content": "x" * 16_000}]
    with patch("asyncio.sleep", new=AsyncMock()) as slept:
        await client._throttle(big, 8192)
        await client._throttle(big, 8192)
    # 16k chars prompt + 8192 completion ~ 12.2k tokens against an 8k/min
    # budget: the first call is already over, so both must be paced.
    assert slept.await_count == 2, "over-budget calls must be paced, not fired"
    assert "api.groq.com" in _TOKEN_BUCKETS


def test_estimate_tokens_covers_prompt_and_completion():
    approx = _estimate_tokens([{"role": "user", "content": "x" * 400}], 200)
    assert approx == pytest.approx(300, abs=2)
