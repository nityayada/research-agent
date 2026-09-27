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
from research_agent.llm.client import LLMClient, LLMDegradedError
from research_agent.models.schemas import FailureCategory

_log = logging.getLogger(__name__)

_AUTH_HINTS = ("invalid api key", "incorrect api key", "unauthorized", "authentication")
_RETIRED_HINTS = (
    "decommissioned",
    "model_not_found",
    "model not found",
    "does not exist",
    "no longer supported",
)
_QUOTA_HINTS = (
    "insufficient_quota",
    "tokens per day",
    "per day",
    "tpd",
    "quota exceeded",
    "billing",
    "rate limit reached for model",  # Groq per-model daily caps read as 429s
)
_CONTEXT_HINTS = (
    "context length",
    "maximum context",
    "too long",
    "too many tokens",
    "token limit",
    "context_length",
    "reduce the length",
)
_MALFORMED_HINTS = (
    "jsondecodeerror",
    "no json",
    "empty content",
    "expecting value",
    "unterminated string",
)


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
    if any(h in msg for h in _QUOTA_HINTS):
        return FailureCategory.QUOTA_EXHAUSTED
    if any(h in msg for h in _CONTEXT_HINTS):
        return FailureCategory.CONTEXT_LENGTH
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


def default_providers_from_settings() -> list[ProviderSpec]:
    """Primary provider + same-account fallbacks, then the optional second
    provider (skipped entirely when its key is blank)."""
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
        self._client_factory = client_factory or (
            lambda spec, model: LLMClient(
                model=model,
                base_url=spec.base_url,
                api_key=spec.api_key,
                reasoning_effort=spec.reasoning_effort,
            )
        )
        self._ineligible: set[tuple[str, str]] = set()
        self.max_transient_retries = max_transient_retries

    def reset(self) -> None:
        """New run: every model is eligible again."""
        self._ineligible.clear()

    def eligible(self) -> list[tuple[ProviderSpec, str]]:
        out: list[tuple[ProviderSpec, str]] = []
        for spec in self.providers:
            if not spec.configured:
                _log.debug("router: provider %s skipped (not configured)", spec.name)
                continue
            for model in spec.models:
                if (spec.name, model) not in self._ineligible:
                    out.append((spec, model))
        return out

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
            raise LLMAllModelsFailed([])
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
                try:
                    result = await client.complete_json(
                        messages,
                        response_schema,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        retries=1,
                        respect_circuit=False,
                    )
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
                    if action == "next":
                        self._ineligible.add((spec.name, model))
                        break
                    if action == "shrink":
                        if on_context_length is not None and not shrunk:
                            messages = on_context_length(messages)
                            shrunk = True
                            continue
                        self._ineligible.add((spec.name, model))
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
            raise LLMAllModelsFailed([])
        tag = f"{stage}:{paper_id}" if paper_id else stage or "llm"
        attempts_log: list[dict] = []
        for spec, model in candidates:
            client = self._client_factory(spec, model)
            transient_tries = 0
            while True:
                started = time.monotonic()
                try:
                    text = await client.complete_text(
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        retries=1,
                        respect_circuit=False,
                    )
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
                    if action == "next":
                        self._ineligible.add((spec.name, model))
                        break
                    # complete_text has no shrink callback: treat as next.
                    if action == "shrink":
                        self._ineligible.add((spec.name, model))
                        break
                    transient_tries += 1
                    await asyncio.sleep(min(2**transient_tries, 20))
                    continue
                latency_ms = int((time.monotonic() - started) * 1000)
                _log.info("%s | %s/%s ok in %dms", tag, spec.name, model, latency_ms)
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
        _ROUTER = LLMRouter()
    return _ROUTER


def reset_router() -> None:
    get_router().reset()
