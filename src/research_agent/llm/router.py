"""Central LLM service: provider/model chain with a failure taxonomy.

Every pipeline stage goes through :func:`get_router` instead of hardcoding
one model. The router walks the configured chain in order and classifies each
failure:

* quota exhausted / retired model / auth misconfiguration -> the model is
  marked ineligible for the rest of the run and the router moves on
  IMMEDIATELY (no retry storm on a dead model or a spent quota);
* rate limited / timeout / provider unavailable -> bounded exponential
  backoff, then the next model;
* context overflow -> one shrunken retry on the same model (other models on
  the same provider share the limit), else the next provider;
* malformed JSON -> no blind retry here; the caller (extraction) performs one
  bounded repair call pinned to the same model, then fails honestly.

When every candidate is exhausted the router raises :class:`LLMAllModelsFailed`
carrying the per-model attempts — callers turn that into a failed (never
fake) analysis status.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
)

from research_agent.config.settings import settings
from research_agent.llm.client import BucketSpillRequired, LLMClient, LLMDegradedError
from research_agent.models.schemas import FailureCategory
from research_agent.storage import db as store

_log = logging.getLogger(__name__)

_AUTH_HINTS = ("invalid api key", "incorrect api key", "unauthorized", "authentication")
_RETIRED_HINTS = (
    "decommissioned",
    "model_not_found",
    "model not found",
    "does not exist",
    "no longer supported",
)
# Daily-budget exhaustion only, and only on a phrase that means the *budget*.
# Groq appends "Need more tokens? Upgrade to Dev Tier today at
# .../settings/billing" to essentially every token-related error -- including
# its per-minute OTPM throttle -- so "billing" cannot distinguish a spent
# budget from a minute that resets in seconds, and neither can "rate limit
# reached for model". Keying on "billing" classified the minute bucket as an
# exhausted quota, which permanently set the model aside and emptied the themes
# and overview of an otherwise healthy run. A real daily cap still says
# "tokens per day" / "per day" / "tpd"; the 413 oversize case is caught earlier
# by _CONTEXT_HINTS.
_QUOTA_HINTS = (
    "insufficient_quota",
    "tokens per day",
    "per day",
    "tpd",
    "quota exceeded",
)
_CONTEXT_HINTS = (
    "context length",
    "maximum context",
    "too long",
    "too many tokens",
    "token limit",
    "context_length",
    "reduce the length",
    # Groq on_demand returns HTTP 413 "Request too large for model <m> on
    # tokens per minute (TPM): Limit <n>, Requested <m+1>" when a single
    # request exceeds the per-request token budget. That is an oversized
    # *prompt*, not a spent quota — the fix is to shrink and retry, never to
    # drain the model chain. Matched before the quota hints because the 413
    # body also mentions "/settings/billing".
    "request too large",
    "reduce your message size",
)
_MALFORMED_HINTS = (
    "jsondecodeerror",
    "no json",
    "empty content",
    "expecting value",
    "unterminated string",
)

# How long a model stays set aside after a refusal whose cause clears on its
# own. Groq's per-minute OTPM bucket resets within ~60s, so that is the wait
# that matches the actual cause. Everything not listed here is permanent for the
# run: auth/config and a retired model do not recover mid-run.
#
# CONTEXT_LENGTH is on this list even though an oversized prompt stays
# oversized. The exclusion is about *this* request: the next stage sends a
# different, usually smaller prompt, and a permanent exclusion meant one 413 in
# the extraction stage removed the model for the themes and overview calls that
# followed ("no LLM models tried"). Within a single call the shrink-and-retry
# path is unchanged, so an oversized prompt still never loops on itself.
_COOLDOWN_BY_CATEGORY: dict[FailureCategory, float] = {
    FailureCategory.RATE_LIMITED: 60.0,
    FailureCategory.TIMEOUT: 60.0,
    FailureCategory.PROVIDER_UNAVAILABLE: 30.0,
    FailureCategory.CONTEXT_LENGTH: 60.0,
}


def classify_failure(exc: Exception) -> FailureCategory:
    """Map an exception (message-first, type-second) to the shared taxonomy.

    Message-first because the client wraps ladder failures in RuntimeError
    whose text still names the root cause ("BadRequestError: ...", "ValueError:
    LLM returned no JSON object").
    """
    if isinstance(exc, LLMDegradedError) and exc.__cause__ is not None:
        exc = exc.__cause__
    # Walk one level of wrapping for non-degraded errors too.
    cause = exc.__cause__
    if isinstance(cause, OpenAIError):
        exc = cause
    msg = f"{type(exc).__name__}: {exc}".casefold()
    if isinstance(exc, AuthenticationError) or any(h in msg for h in _AUTH_HINTS):
        return FailureCategory.AUTH_OR_CONFIG
    if isinstance(exc, PermissionDeniedError):
        return FailureCategory.AUTH_OR_CONFIG
    if isinstance(exc, NotFoundError) or any(h in msg for h in _RETIRED_HINTS):
        return FailureCategory.RETIRED_MODEL
    if any(h in msg for h in _CONTEXT_HINTS):
        return FailureCategory.CONTEXT_LENGTH
    if any(h in msg for h in _QUOTA_HINTS):
        return FailureCategory.QUOTA_EXHAUSTED
    if any(h in msg for h in _MALFORMED_HINTS):
        return FailureCategory.MALFORMED_JSON
    if isinstance(exc, RateLimitError):
        return FailureCategory.RATE_LIMITED
    if isinstance(exc, (APITimeoutError, TimeoutError)):
        return FailureCategory.TIMEOUT
    if isinstance(exc, APIConnectionError):
        return FailureCategory.PROVIDER_UNAVAILABLE
    if isinstance(exc, BadRequestError):
        return FailureCategory.INVALID_RESPONSE
    if isinstance(exc, ValueError):
        return FailureCategory.MALFORMED_JSON
    return FailureCategory.UNKNOWN


@dataclass
class ProviderSpec:
    name: str
    base_url: str
    api_key: str | None
    models: list[str]
    reasoning_effort: str | None = None

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.models)


class LLMAllModelsFailed(RuntimeError):
    """Every candidate model failed. Carries the per-model attempt log."""

    def __init__(self, attempts: list[dict]):
        self.attempts = attempts
        summary = "; ".join(f"{a['provider']}/{a['model']}: {a['category']}" for a in attempts)
        super().__init__(f"all LLM models failed ({summary})" if summary else "no LLM models tried")

def _split_models(value: str | None) -> list[str]:
    return [m.strip() for m in (value or "").split(",") if m.strip()]


def _input_chars(messages: list[dict[str, str]]) -> int:
    return sum(len(str(m.get("content") or "")) for m in messages)


def _output_chars(result) -> int:
    try:
        return len(json.dumps(result, default=str))
    except Exception:  # noqa: BLE001
        return 0


def _bucket_wait_ms(client) -> int:
    """Per-call token-bucket wait, from the client that just ran.

    ``getattr`` defaults to 0 but a MagicMock fake client auto-creates the
    attribute as a child mock, so guard on the value actually being a number.
    """
    value = getattr(client, "last_throttle_wait_ms", 0)
    return value if isinstance(value, int) else 0


async def _log_call(
    status: str,
    stage: str,
    paper_id: str | None,
    provider: str | None,
    model: str | None,
    latency_ms: int | None,
    attempts: int,
    category: str | None = None,
    input_chars: int | None = None,
    output_chars: int | None = None,
    bucket_wait_ms: int | None = None,
) -> None:
    """Persist one LLM-call observability row off the event loop. Never raises
    (a logging hiccup must not fail the LLM request it reports)."""
    try:
        await asyncio.to_thread(
            store.record_llm_call,
            stage=stage,
            status=status,
            paper_id=paper_id,
            provider=provider,
            model=model,
            failure_category=category,
            attempts=attempts,
            latency_ms=latency_ms,
            input_chars=input_chars,
            output_chars=output_chars,
            bucket_wait_ms=bucket_wait_ms,
        )
    except Exception:  # noqa: BLE001
        _log.debug("LLM call logging skipped (best-effort)")


def default_providers_from_settings() -> list[ProviderSpec]:
    """Primary provider + same-account fallbacks, then the optional second
    provider (skipped entirely when its key is blank). A bare
    OPENROUTER_API_KEY sets OpenRouter as the failure-over provider — a spent
    same-account quota is only fixed by a *different* key, not another model
    id on Groq, so this gives real provider-level fallback."""
    primary_models = [settings.LLM_MODEL, *_split_models(settings.LLM_FALLBACK_MODELS)]
    seen: set[str] = set()
    primary_models = [m for m in primary_models if m and not (m in seen or seen.add(m))]
    providers = [
        ProviderSpec(
            name=settings.LLM_PROVIDER or "groq",
            base_url=settings.LLM_BASE_URL or "https://api.groq.com/openai/v1",
            api_key=settings.LLM_API_KEY,
            models=primary_models,
            reasoning_effort=settings.LLM_REASONING_EFFORT,
        )
    ]
    if settings.LLM_SECONDARY_BASE_URL and settings.LLM_SECONDARY_API_KEY:
        providers.append(
            ProviderSpec(
                name=settings.LLM_SECONDARY_PROVIDER or "secondary",
                base_url=settings.LLM_SECONDARY_BASE_URL,
                api_key=settings.LLM_SECONDARY_API_KEY,
                models=_split_models(settings.LLM_SECONDARY_MODELS),
                reasoning_effort=settings.LLM_REASONING_EFFORT,
            )
        )
    elif settings.OPENROUTER_API_KEY:
        providers.append(
            ProviderSpec(
                name="openrouter",
                base_url=settings.LLM_OPENROUTER_BASE_URL,
                api_key=settings.OPENROUTER_API_KEY,
                models=_split_models(settings.LLM_OPENROUTER_MODELS),
                reasoning_effort=settings.LLM_REASONING_EFFORT,
            )
        )
    return providers


class LLMRouter:
    """Walks the provider chain with per-run model eligibility."""

    def __init__(
        self,
        providers: list[ProviderSpec] | None = None,
        client_factory=None,
        max_transient_retries: int = 2,
    ):
        self.providers = providers if providers is not None else default_providers_from_settings()
        self._client_factory = client_factory or self._default_client
        self._ineligible: dict[tuple[str, str], float | None] = {}
        # Why each model is currently set aside, so an empty chain can say so.
        self._exclusion_reason: dict[tuple[str, str], str] = {}
        self.max_transient_retries = max_transient_retries

    def _default_client(self, spec: ProviderSpec, model: str) -> LLMClient:
        """Build the client for one candidate.

        Wait-or-spill is enabled only when a later provider is configured to
        receive the spilled call — a drained primary budget should not park a
        run for minutes when a fallback key exists, but spilling with no target
        would just fail the call.
        """
        spill_after_s = None
        if settings.LLM_SPILL_WAIT_S > 0:
            idx = next(
                (i for i, p in enumerate(self.providers) if p is spec),
                len(self.providers),
            )
            if any(p.configured for p in self.providers[idx + 1 :]):
                spill_after_s = settings.LLM_SPILL_WAIT_S
        return LLMClient(
            model=model,
            base_url=spec.base_url,
            api_key=spec.api_key,
            reasoning_effort=spec.reasoning_effort,
            spill_after_s=spill_after_s,
        )

    def reset(self) -> None:
        """New run: every model is eligible again."""
        self._ineligible.clear()
        self._exclusion_reason.clear()

    def _mark_ineligible(self, key: tuple[str, str], category: FailureCategory) -> None:
        """Set a model aside -- for a cooldown when the cause may clear itself.

        Auth/config and retired-model failures are permanent, but a rate limit,
        a timeout, or an unavailable provider is not: the window resets in
        seconds. A flat permanent set turned a single minute-bucket throttle
        inside a run into permanent failure for every stage scheduled after it,
        which is how one run produced eight analysed papers and then no themes,
        no relationships, and no overview ("no LLM models tried").
        """
        cooldown = _COOLDOWN_BY_CATEGORY.get(category)
        self._exclusion_reason[key] = category.value
        if cooldown is None:
            self._ineligible[key] = None
        else:
            self._ineligible[key] = time.monotonic() + cooldown

    def eligible(self) -> list[tuple[ProviderSpec, str]]:
        now = time.monotonic()
        for key in [k for k, until in self._ineligible.items() if until is not None and until <= now]:
            del self._ineligible[key]
            self._exclusion_reason.pop(key, None)
            _log.info("router: %s/%s eligible again after cooldown", *key)
        out: list[tuple[ProviderSpec, str]] = []
        for spec in self.providers:
            if not spec.configured:
                _log.debug("router: provider %s skipped (not configured)", spec.name)
                continue
            for model in spec.models:
                if (spec.name, model) not in self._ineligible:
                    out.append((spec, model))
        return out

    def _empty_chain_attempts(self) -> list[dict]:
        """Say why the chain is empty instead of reporting zero models tried.

        "no LLM models tried" was indistinguishable from "no models are
        configured", so a run whose models were all cooling off read as a
        misconfiguration. When every model is set aside, the categories that
        set them aside are the actual diagnosis.
        """
        return [
            {
                "provider": name,
                "model": model,
                "category": self._exclusion_reason.get((name, model), "excluded"),
                "error": "every configured model is currently set aside",
            }
            for name, model in self._ineligible
        ]

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        response_schema: dict,
        max_tokens: int = 2048,
        temperature: float = 0.5,
        stage: str = "",
        paper_id: str | None = None,
        pinned: tuple[str, str] | None = None,
        on_context_length=None,
    ) -> tuple[dict, dict]:
        """Structured call across the chain. Returns (result, provenance);
        provenance is {"provider", "model", "attempts", "failure_category"}."""
        candidates = self.eligible()
        if pinned is not None:
            candidates = [(s, m) for s, m in candidates if (s.name, m) == pinned]
            if not candidates:
                raise LLMAllModelsFailed(
                    [
                        {
                            "provider": pinned[0],
                            "model": pinned[1],
                            "category": FailureCategory.UNKNOWN.value,
                            "error": "pinned model is not configured/eligible",
                        }
                    ]
                )
        if not candidates:
            raise LLMAllModelsFailed(self._empty_chain_attempts())
        tag = f"{stage}:{paper_id}" if paper_id else stage or "llm"

        attempts_log: list[dict] = []
        shrunk = False
        for spec, model in candidates:
            client = self._client_factory(spec, model)
            transient_tries = 0
            tries = 0
            while True:
                started = time.monotonic()
                tries += 1
                input_chars = _input_chars(messages)
                try:
                    result = await client.complete_json(
                        messages,
                        response_schema,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        retries=1,
                        respect_circuit=False,
                    )
                except BucketSpillRequired as exc:
                    # Routing, not failure: the primary's budget is drained
                    # beyond the spill threshold, so hand the call to the next
                    # provider without retry/cooldown/ineligibility, and do NOT
                    # mark the model aside — it stays eligible for the next,
                    # possibly smaller call.
                    _log.info(
                        "%s | %s/%s spilled to next provider (%s)",
                        tag,
                        spec.name,
                        model,
                        exc,
                    )
                    await _log_call(
                        "spilled", stage, paper_id, spec.name, model,
                        int((time.monotonic() - started) * 1000), tries,
                        input_chars=input_chars,
                        bucket_wait_ms=_bucket_wait_ms(client),
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    category = classify_failure(exc)
                    attempts_log.append(
                        {
                            "provider": spec.name,
                            "model": model,
                            "category": category.value,
                            "error": f"{type(exc).__name__}: {exc}"[:300],
                        }
                    )
                    _log.warning(
                        "%s | %s/%s failed: %s (%s)",
                        tag,
                        spec.name,
                        model,
                        category.value,
                        str(exc)[:160],
                    )
                    action = self._action_for(category, transient_tries)
                    latency = int((time.monotonic() - started) * 1000)
                    if action == "next":
                        self._mark_ineligible((spec.name, model), category)
                        await _log_call(
                            "failed", stage, paper_id, spec.name, model,
                            latency, tries, category=category.value,
                            input_chars=input_chars,
                            bucket_wait_ms=_bucket_wait_ms(client),
                        )
                        break
                    if action == "shrink":
                        if on_context_length is not None and not shrunk:
                            messages = on_context_length(messages)
                            shrunk = True
                            continue
                        self._mark_ineligible((spec.name, model), category)
                        await _log_call(
                            "failed", stage, paper_id, spec.name, model,
                            latency, tries, category=category.value,
                            input_chars=input_chars,
                            bucket_wait_ms=_bucket_wait_ms(client),
                        )
                        break
                    transient_tries += 1
                    await asyncio.sleep(min(2**transient_tries, 20))
                    continue
                latency_ms = int((time.monotonic() - started) * 1000)
                _log.info(
                    "%s | %s/%s ok in %dms (attempt %d)",
                    tag,
                    spec.name,
                    model,
                    latency_ms,
                    tries,
                )
                await _log_call(
                    "success", stage, paper_id, spec.name, model, latency_ms,
                    tries, input_chars=input_chars, output_chars=_output_chars(result),
                    bucket_wait_ms=_bucket_wait_ms(client),
                )
                return result, {
                    "provider": spec.name,
                    "model": model,
                    "attempts": tries,
                    "failure_category": None,
                }
        raise LLMAllModelsFailed(attempts_log)

    def _action_for(self, category: FailureCategory, transient_tries: int) -> str:
        """next = move to the next model now; shrink = one shrunken retry on
        the same model; retry = bounded backoff on the same model."""
        if category in (
            FailureCategory.QUOTA_EXHAUSTED,
            FailureCategory.RETIRED_MODEL,
            FailureCategory.AUTH_OR_CONFIG,
            FailureCategory.MALFORMED_JSON,
        ):
            return "next"
        if category == FailureCategory.CONTEXT_LENGTH:
            return "shrink"
        if category in (
            FailureCategory.RATE_LIMITED,
            FailureCategory.TIMEOUT,
            FailureCategory.PROVIDER_UNAVAILABLE,
        ):
            return "retry" if transient_tries < self.max_transient_retries else "next"
        # INVALID_RESPONSE / UNKNOWN: one immediate retry, then move on.
        return "retry" if transient_tries < 1 else "next"

    async def complete_text(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.5,
        stage: str = "",
        paper_id: str | None = None,
    ) -> tuple[str, dict]:
        """Plain completion across the chain. Returns (text, provenance)."""
        candidates = self.eligible()
        if not candidates:
            raise LLMAllModelsFailed(self._empty_chain_attempts())
        tag = f"{stage}:{paper_id}" if paper_id else stage or "llm"
        attempts_log: list[dict] = []
        for spec, model in candidates:
            client = self._client_factory(spec, model)
            transient_tries = 0
            while True:
                started = time.monotonic()
                input_chars = _input_chars(messages)
                try:
                    text = await client.complete_text(
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        retries=1,
                        respect_circuit=False,
                    )
                except BucketSpillRequired as exc:
                    _log.info(
                        "%s | %s/%s spilled to next provider (%s)",
                        tag,
                        spec.name,
                        model,
                        exc,
                    )
                    await _log_call(
                        "spilled", stage, paper_id, spec.name, model,
                        int((time.monotonic() - started) * 1000),
                        transient_tries + 1,
                        input_chars=input_chars,
                        bucket_wait_ms=_bucket_wait_ms(client),
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    category = classify_failure(exc)
                    attempts_log.append(
                        {
                            "provider": spec.name,
                            "model": model,
                            "category": category.value,
                            "error": f"{type(exc).__name__}: {exc}"[:300],
                        }
                    )
                    action = self._action_for(category, transient_tries)
                    latency = int((time.monotonic() - started) * 1000)
                    if action == "next":
                        self._mark_ineligible((spec.name, model), category)
                        await _log_call(
                            "failed", stage, paper_id, spec.name, model,
                            latency, transient_tries + 1, category=category.value,
                            input_chars=input_chars,
                            bucket_wait_ms=_bucket_wait_ms(client),
                        )
                        break
                    # complete_text has no shrink callback: treat as next.
                    if action == "shrink":
                        self._mark_ineligible((spec.name, model), category)
                        await _log_call(
                            "failed", stage, paper_id, spec.name, model,
                            latency, transient_tries + 1, category=category.value,
                            input_chars=input_chars,
                            bucket_wait_ms=_bucket_wait_ms(client),
                        )
                        break
                    transient_tries += 1
                    await asyncio.sleep(min(2**transient_tries, 20))
                    continue
                latency_ms = int((time.monotonic() - started) * 1000)
                _log.info("%s | %s/%s ok in %dms", tag, spec.name, model, latency_ms)
                await _log_call(
                    "success", stage, paper_id, spec.name, model, latency_ms,
                    transient_tries + 1, input_chars=input_chars,
                    output_chars=_output_chars(text),
                    bucket_wait_ms=_bucket_wait_ms(client),
                )
                return text, {
                    "provider": spec.name,
                    "model": model,
                    "attempts": transient_tries + 1,
                    "failure_category": None,
                }
        raise LLMAllModelsFailed(attempts_log)

    async def probe_chain(self) -> list[dict]:
        """Preflight: which chain models are actually served (one GET /models
        per configured provider). Never raises."""
        import httpx

        report: list[dict] = []
        for spec in self.providers:
            if not spec.configured:
                report.append(
                    {"provider": spec.name, "ok": False, "detail": "not configured", "models": []}
                )
                continue
            try:
                async with httpx.AsyncClient(timeout=10.0) as http:
                    resp = await http.get(
                        f"{spec.base_url.rstrip('/')}/models",
                        headers={"Authorization": f"Bearer {spec.api_key or ''}"},
                    )
            except Exception as exc:  # noqa: BLE001
                report.append(
                    {
                        "provider": spec.name,
                        "ok": False,
                        "detail": f"unreachable: {type(exc).__name__}",
                        "models": [],
                    }
                )
                continue
            if resp.status_code != 200:
                report.append(
                    {
                        "provider": spec.name,
                        "ok": False,
                        "detail": f"HTTP {resp.status_code}",
                        "models": [],
                    }
                )
                continue
            try:
                live = {m.get("id") for m in resp.json().get("data", []) if isinstance(m, dict)}
            except Exception:  # noqa: BLE001
                live = set()
            missing = [m for m in spec.models if m not in live]
            report.append(
                {
                    "provider": spec.name,
                    "ok": not missing,
                    "detail": (
                        "all chain models served"
                        if not missing
                        else f"not served here: {', '.join(missing)}"
                    ),
                    "models": [{"model": m, "served": m in live} for m in spec.models],
                }
            )
        return report


_ROUTER: LLMRouter | None = None


def get_router() -> LLMRouter:
    """Process-wide router (eligibility is per-run; reset each run)."""
    global _ROUTER
    if _ROUTER is None:
        _ROUTER = LLMRouter(max_transient_retries=settings.LLM_MAX_TRANSIENT_RETRIES)
    return _ROUTER


def reset_router() -> None:
    get_router().reset()
