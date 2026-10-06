"""Unit tests for the LLM router (provider chain + failure taxonomy)."""

import time
from unittest.mock import AsyncMock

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

from research_agent.config.settings import settings
from research_agent.llm.router import (
    LLMAllModelsFailed,
    LLMRouter,
    ProviderSpec,
    classify_failure,
    get_router,
    reset_router,
)
from research_agent.models.schemas import FailureCategory


@pytest.fixture(autouse=True)
def _tmp_db(tmp_path, monkeypatch):
    """Per-request observability rows are written to the DB: isolate the log
    table from repo data and give the SQLite store somewhere to exist."""
    from research_agent.storage import db as store

    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    store.init_db()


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


def _groq_request_too_large() -> BadRequestError:
    msg = (
        "Request too large for model `openai/gpt-oss-120b` in organization "
        "`org_x` service tier `on_demand` on tokens per minute (TPM): Limit "
        "8000, Requested 8087, please reduce your message size and try again. "
        "Need more tokens? Upgrade to Dev Tier today at "
        "https://console.groq.com/settings/billing"
    )
    return BadRequestError(msg, response=_resp(413, msg), body=None)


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
    # Groq on_demand "Request too large ... please reduce your message size"
    # (HTTP 413) is an oversized prompt, not a spent quota — even though the
    # body also mentions "/settings/billing". Shrink-and-retry, never give up.
    assert classify_failure(_groq_request_too_large()) == FailureCategory.CONTEXT_LENGTH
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
async def test_request_too_large_shrinks_once_on_same_model():
    """A Groq 413 ("reduce your message size") must trigger the ONE shrunken
    retry on the same model instead of failing over to the fallback."""
    seen_messages: list = []

    def factory(spec, model):
        from unittest.mock import AsyncMock

        mock = AsyncMock()
        state = {"n": 0}

        async def fake(messages, *args, **kwargs):
            seen_messages.append(messages)
            state["n"] += 1
            if state["n"] == 1:
                raise _groq_request_too_large()
            return {"ok": "shrunk"}

        mock.complete_json = fake
        return mock

    router = LLMRouter(
        providers=[ProviderSpec("groq", "https://x", "key", ["m112", "m20b"])],
        client_factory=factory,
    )
    result, prov = await router.complete_json(
        [{"role": "user", "content": "LONG"}],
        {},
        on_context_length=lambda msgs: [{"role": "user", "content": "SHORT"}],
    )
    assert result == {"ok": "shrunk"}
    assert prov["model"] == "m112"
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
    router._ineligible[("groq", "whatever")] = None
    reset_router()
    assert ("groq", "whatever") not in get_router()._ineligible


def _hermetic_providers(monkeypatch, **overrides):
    """Provider specs with no developer .env values able to leak in.

    Both provider tests below select the spec named "openrouter", so with
    LLM_PROVIDER=openrouter in a real .env the *primary* spec matched and its
    real LLM_API_KEY was asserted on -- which printed a live API key into test
    output. Pinning the name and the key keeps them independent of .env.
    """
    from research_agent.llm import router as router_mod

    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://primary.invalid/v1")
    monkeypatch.setattr(settings, "LLM_API_KEY", "sk-primary-test")
    monkeypatch.setattr(settings, "LLM_MODEL", "primary-model")
    monkeypatch.setattr(settings, "LLM_FALLBACK_MODELS", "primary-fallback")
    monkeypatch.setattr(settings, "LLM_SECONDARY_BASE_URL", "")
    monkeypatch.setattr(settings, "LLM_SECONDARY_API_KEY", None)
    for name, value in overrides.items():
        monkeypatch.setattr(settings, name, value)
    return router_mod.default_providers_from_settings()


def test_default_providers_add_openrouter_fallback(monkeypatch):
    providers = _hermetic_providers(monkeypatch, OPENROUTER_API_KEY="sk-test")
    names = [p.name for p in providers]
    assert "openrouter" in names
    orp = next(p for p in providers if p.name == "openrouter")
    assert orp.base_url == settings.LLM_OPENROUTER_BASE_URL
    assert orp.api_key == "sk-test"
    assert orp.models  # non-empty model list
    # OpenRouter sits AFTER the primary provider (fallback, not primary).
    assert names[0] == "groq"


def test_default_providers_skip_openrouter_without_key(monkeypatch):
    names = [p.name for p in _hermetic_providers(monkeypatch, OPENROUTER_API_KEY=None)]
    assert "openrouter" not in names


def test_default_providers_never_expose_a_configured_key_as_the_primary(monkeypatch):
    """A developer's real key must never reach a spec the tests read back."""
    providers = _hermetic_providers(monkeypatch, OPENROUTER_API_KEY="sk-or-fallback")
    assert [p.api_key for p in providers] == ["sk-primary-test", "sk-or-fallback"]
    # Every key a spec carries came from an explicit test value, not .env.
    assert all(p.api_key.endswith("-test") or p.api_key.endswith("fallback") for p in providers)


@pytest.mark.asyncio
async def test_complete_json_logs_per_request_observability(monkeypatch):
    """Every successful request logs provider/model/sizes/latency/attempts."""
    from research_agent.llm import router as router_mod

    calls: list[dict] = []

    async def fake_log_call(
        status, stage, paper_id, provider, model, latency_ms, attempts,
        category=None, input_chars=None, output_chars=None, bucket_wait_ms=None,
    ):
        calls.append(
            {
                "status": status,
                "stage": stage,
                "paper_id": paper_id,
                "provider": provider,
                "model": model,
                "latency_ms": latency_ms,
                "attempts": attempts,
                "failure_category": category,
                "input_chars": input_chars,
                "output_chars": output_chars,
                "bucket_wait_ms": bucket_wait_ms,
            }
        )

    monkeypatch.setattr(router_mod, "_log_call", fake_log_call)
    router, _calls = _fake_router({"m1": [{"ok": 1}]})
    _result, prov = await router.complete_json(
        [{"role": "user", "content": "hi"}],
        {},
        stage="extract",
        paper_id="1706.03762",
    )
    assert len(calls) == 1
    log = calls[0]
    assert log["status"] == "success"
    assert log["provider"] == "groq" and log["model"] == "m1"
    assert log["stage"] == "extract" and log["paper_id"] == "1706.03762"
    assert log["attempts"] == 1
    assert log["latency_ms"] is not None and log["latency_ms"] >= 0
    assert log["input_chars"] == 2  # "hi"
    assert log["output_chars"] is not None and log["output_chars"] > 0
    assert log["bucket_wait_ms"] == 0  # unthrottled client reports no wait
    assert prov["model"] == "m1"


@pytest.mark.asyncio
async def test_complete_json_logs_failed_per_model(monkeypatch):
    from research_agent.llm import router as router_mod

    calls: list[dict] = []

    async def fake_log_call(
        status, stage, paper_id, provider, model, latency_ms, attempts,
        category=None, input_chars=None, output_chars=None, bucket_wait_ms=None,
    ):
        calls.append(
            {
                "status": status,
                "stage": stage,
                "paper_id": paper_id,
                "provider": provider,
                "model": model,
                "latency_ms": latency_ms,
                "attempts": attempts,
                "failure_category": category,
                "input_chars": input_chars,
                "output_chars": output_chars,
                "bucket_wait_ms": bucket_wait_ms,
            }
        )

    monkeypatch.setattr(router_mod, "_log_call", fake_log_call)
    router, _calls = _fake_router({"dead": [_quota_exhausted()], "live": [{"ok": 1}]})
    _result, prov = await router.complete_json([], {}, stage="rerank")
    failed = [c for c in calls if c["status"] == "failed"]
    ok = [c for c in calls if c["status"] == "success"]
    assert len(failed) == 1 and len(ok) == 1
    assert failed[0]["model"] == "dead"
    assert failed[0]["failure_category"] == "quota_exhausted"
    assert ok[0]["model"] == "live"
    assert prov["model"] == "live"


def test_groq_minute_otpm_throttle_is_not_a_spent_quota():
    """Groq's per-minute bucket and its daily cap share a phrase; only one is fatal.

    Both read as a 429 "Rate limit reached for model ...", but the minute bucket
    resets in seconds. Treating it as quota exhausted set the model aside
    permanently, which is what emptied the themes/relationships/overview of a
    run whose earlier stages had succeeded.
    """
    minute = _rate_limit(
        "Rate limit reached for model `openai/gpt-oss-20b`. "
        "Please try again in 12.5s"
    )
    assert classify_failure(minute) == FailureCategory.RATE_LIMITED
    # The genuine daily cap still classifies as a quota: it says so.
    assert classify_failure(_quota_exhausted()) == FailureCategory.QUOTA_EXHAUSTED


@pytest.mark.asyncio
async def test_rate_limited_model_returns_after_its_cooldown():
    """A minute-bucket throttle must not disqualify a model for the whole run."""
    router, calls = _fake_router({"m1": [_rate_limit()]}, max_transient_retries=0)
    assert [m for _s, m in router.eligible()] == ["m1"]

    with pytest.raises(LLMAllModelsFailed):
        await router.complete_json([], {})

    # Set aside with a finite cooldown, not a permanent exclusion.
    assert router._ineligible[("groq", "m1")] is not None
    assert [m for _s, m in router.eligible()] == []

    # Expire the cooldown the way the passage of time would.
    router._ineligible[("groq", "m1")] = time.monotonic() - 1
    assert [m for _s, m in router.eligible()] == ["m1"]
    assert calls == ["m1"]


@pytest.mark.asyncio
async def test_quota_exhausted_model_stays_set_aside():
    """The one failure that is genuinely terminal keeps its permanent exclusion."""
    router, _calls = _fake_router({"m1": [_quota_exhausted()]})
    with pytest.raises(LLMAllModelsFailed):
        await router.complete_json([], {})
    assert router._ineligible[("groq", "m1")] is None
    assert router.eligible() == []


@pytest.mark.asyncio
async def test_a_throttled_chain_recovers_within_the_run():
    """The failure this fixes: one throttle emptied every later stage of the run.

    Both models are throttled mid-run, which used to leave ``eligible()`` empty
    so the following stages raised "no LLM models tried" and the run reported a
    landscape with no themes, no relationships, and no overview.
    """
    behaviors: dict[str, list] = {"m1": [_rate_limit()], "m2": [_rate_limit()]}
    router, _calls = _fake_router(behaviors, max_transient_retries=0)
    with pytest.raises(LLMAllModelsFailed):
        await router.complete_json([], {}, stage="extract")
    assert router.eligible() == [], "both models are cooling down right now"

    # The minute window resets and the cooldowns expire.
    behaviors["m1"] = [{"ok": 1}]
    behaviors["m2"] = [{"ok": 1}]
    for key in list(router._ineligible):
        router._ineligible[key] = time.monotonic() - 1

    result, prov = await router.complete_json([], {}, stage="themes")
    assert result == {"ok": 1}
    assert prov["model"] == "m1"


def test_groq_billing_promo_does_not_read_as_a_spent_quota():
    """The phrase that actually misclassified a minute throttle.

    Groq appends "Upgrade to Dev Tier today at .../settings/billing" to its
    per-minute OTPM 429 as well, so keying the quota hints on "billing" filed a
    throttle that resets in 12s under QUOTA_EXHAUSTED -- permanently. Verified
    against a real message captured from the live run.
    """
    live = (
        "RateLimitError: Error code: 429 - {'error': {'message': 'Rate limit "
        "reached for model `openai/gpt-oss-120b` in organization `org_x` service "
        "tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 2193, "
        "Requested 7431. Please try again in 12.18s. Need more tokens? Upgrade to "
        "Dev Tier today at https://console.groq.com/settings/billing'}}"
    )
    assert classify_failure(_rate_limit(live)) == FailureCategory.RATE_LIMITED


@pytest.mark.asyncio
async def test_an_oversized_prompt_does_not_exclude_a_model_for_the_rest_of_the_run():
    """A 413 is about that request; the next stage sends a smaller one."""
    too_big = _rate_limit(
        "Request too large for model `qwen/qwen3.8-27b` on tokens per minute "
        "(TPM): Limit 8192, Requested 9001. Please reduce your message size."
    )
    assert classify_failure(too_big) == FailureCategory.CONTEXT_LENGTH
    router, _calls = _fake_router({"m1": [too_big]})
    with pytest.raises(LLMAllModelsFailed):
        await router.complete_json([], {})
    # Stored as a cooldown, not a permanent exclusion.
    assert router._ineligible[("groq", "m1")] is not None
    assert router.eligible() == []
    router._ineligible[("groq", "m1")] = time.monotonic() - 1
    assert [m for _s, m in router.eligible()] == ["m1"]


@pytest.mark.asyncio
async def test_an_empty_chain_names_why_each_model_is_unavailable():
    """"no LLM models tried" read as a misconfiguration, not a throttle."""
    router, _calls = _fake_router({"m1": [_rate_limit()]}, max_transient_retries=0)
    with pytest.raises(LLMAllModelsFailed):
        await router.complete_json([], {}, stage="themes")
    with pytest.raises(LLMAllModelsFailed) as excinfo:
        await router.complete_json([], {}, stage="overview")
    message = str(excinfo.value)
    assert "no LLM models tried" not in message
    assert "groq/m1: rate_limited" in message


def test_an_unconfigured_chain_still_says_no_models_were_configured():
    """Kept distinct from the throttled chain: nothing is set up at all."""
    router = LLMRouter(providers=[ProviderSpec("groq", "", None, [])])
    attempts = router._empty_chain_attempts()
    assert attempts == []
    assert "no LLM models tried" in str(LLMAllModelsFailed(attempts))


# --- Wait-or-spill (Phase 5) ----------------------------------------------
# A drained primary budget is routing information, not a failure: the router
# hands the call to the next provider without retry/cooldown and without
# marking the primary ineligible (it stays available for the next, smaller call).

@pytest.mark.asyncio
async def test_a_spilled_call_routes_to_the_next_provider(monkeypatch):
    """A primary that would wait past the spill threshold hands off cleanly."""
    from research_agent.llm import router as router_mod
    from research_agent.llm.client import BucketSpillRequired

    calls: list[dict] = []

    async def fake_log_call(
        status, stage, paper_id, provider, model, latency_ms, attempts,
        category=None, input_chars=None, output_chars=None, bucket_wait_ms=None,
    ):
        calls.append(
            {"status": status, "provider": provider, "bucket_wait_ms": bucket_wait_ms}
        )

    async def spilled_json(*_a, **_k):
        raise BucketSpillRequired(25.0, "api.groq.com")

    async def ok_json(*_a, **_k):
        return {"ok": 1}

    def factory(spec, model):
        mock = AsyncMock()
        if spec.name == "groq":
            mock.complete_json = spilled_json
            mock.last_throttle_wait_ms = 25_000
        else:
            mock.complete_json = ok_json
        return mock

    monkeypatch.setattr(router_mod, "_log_call", fake_log_call)
    providers = [
        ProviderSpec("groq", "https://groq/v1", "key", ["primary"]),
        ProviderSpec("nvidia", "https://nvidia/v1", "key2", ["fallback"]),
    ]
    router = LLMRouter(providers=providers, client_factory=factory)
    result, prov = await router.complete_json([], {}, stage="extract")

    assert result == {"ok": 1}
    assert prov["provider"] == "nvidia" and prov["model"] == "fallback"
    # The primary was NOT marked ineligible: it stays for the next call.
    assert "primary" in [m for _s, m in router.eligible()]
    spilled = [c for c in calls if c["status"] == "spilled"]
    assert len(spilled) == 1
    assert spilled[0]["provider"] == "groq"
    assert spilled[0]["bucket_wait_ms"] == 25_000
    assert len([c for c in calls if c["status"] == "success"]) == 1


def test_default_client_enables_spill_only_when_a_later_provider_exists():
    """A primary only gets spill_after_s when there is a configured target."""
    primary = ProviderSpec("groq", "https://groq/v1", "key", ["m1"])

    single = LLMRouter(providers=[primary])
    assert single._default_client(primary, "m1").spill_after_s is None

    secondary = ProviderSpec("nvidia", "https://nvidia/v1", "key2", ["m2"])
    chain = LLMRouter(providers=[primary, secondary])
    assert chain._default_client(primary, "m1").spill_after_s == pytest.approx(
        settings.LLM_SPILL_WAIT_S
    )
    assert chain._default_client(secondary, "m2").spill_after_s is None

    # A not-configured "secondary" is no spill target at all.
    unconfigured = ProviderSpec("nvidia", "", None, [])
    noop = LLMRouter(providers=[primary, unconfigured])
    assert noop._default_client(primary, "m1").spill_after_s is None
