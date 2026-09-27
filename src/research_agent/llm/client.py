import logging
from typing import Any

from openai import (
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
)

from research_agent.config.settings import settings

_log = logging.getLogger(__name__)

# --- Quota circuit breaker ------------------------------------------------
# On budget-limited providers (e.g. Groq on_demand: 200k output tokens/day,
# throttled output-tokens/min) one exhausted quota can stall every remaining
# LLM call behind long retry backoffs — turning a ~25-min run into a 40+ min
# one that still produces less. Instead we track failures process-wide and,
# once the quota looks spent, flip to "degraded" so every subsequent call
# fails instantly. Stages then fall back to their cheap deterministic paths
# (rule-based queries/themes, heuristic rerank, minimal insights) fast.
_DEGRADED = False
_CONSECUTIVE_RATE_LIMITS = 0
_MAX_CONSECUTIVE_RATE_LIMITS = 2
# The last terminal/final LLM failure, in plain words. Stages read this (via
# last_llm_error) to tell the user *why* a run degraded instead of guessing
# ("quota exhausted" vs "model retired" vs auth failure).
_LAST_LLM_ERROR: str | None = None


def _is_degraded() -> bool:
    return _DEGRADED


def is_llm_degraded() -> bool:
    """Public read of the process-wide degraded flag (quota exhausted). Lets
    the API warn before a run starts and label metadata-only runs in the UI."""
    return _DEGRADED


def reset_llm_availability() -> None:
    """Call once at the start of a research run so a previous run's quota
    exhaustion doesn't leak into (and needlessly degrade) the next one."""
    global _DEGRADED, _CONSECUTIVE_RATE_LIMITS, _LAST_LLM_ERROR
    _DEGRADED = False
    _CONSECUTIVE_RATE_LIMITS = 0
    _LAST_LLM_ERROR = None


# Permanent provider rejections: retrying (or trying other response-format
# strategies) can never succeed, so these degrade immediately with the real
# reason instead of burning N calls x M strategies per paper.
_TERMINAL_ERROR_TYPES = (
    AuthenticationError,
    PermissionDeniedError,
    NotFoundError,
)
_TERMINAL_MESSAGE_HINTS = (
    "decommissioned",
    "model_not_found",
    "model not found",
    "does not exist",
    "no longer supported",
    "invalid api key",
    "incorrect api key",
    "insufficient_quota",
)


def last_llm_error() -> str | None:
    """Plain-words reason for the current degraded state (None when the LLM
    is healthy). Used for UI error messages and run metadata."""
    return _LAST_LLM_ERROR


def _terminal_reason(exc: Exception) -> str | None:
    """Return a plain-words reason if `exc` is a permanent rejection, else None."""
    message = str(exc)
    lowered = message.casefold()
    if isinstance(exc, BadRequestError) and not any(h in lowered for h in _TERMINAL_MESSAGE_HINTS):
        return None  # e.g. "unsupported response_format": fallback strategies may work
    if isinstance(exc, _TERMINAL_ERROR_TYPES) or any(h in lowered for h in _TERMINAL_MESSAGE_HINTS):
        detail = message.strip().splitlines()[0] if message.strip() else type(exc).__name__
        return f"{type(exc).__name__}: {detail}"[:400]
    return None


def _mark_terminal(reason: str) -> None:
    global _DEGRADED, _LAST_LLM_ERROR
    _DEGRADED = True
    _LAST_LLM_ERROR = reason
    _log.error("LLM permanently unavailable; switching to degraded mode. %s", reason)


def _note_llm_error(exc: Exception) -> None:
    global _DEGRADED, _CONSECUTIVE_RATE_LIMITS
    terminal = _terminal_reason(exc)
    if terminal is not None:
        _mark_terminal(terminal)
        return
    if not isinstance(exc, RateLimitError):
        _CONSECUTIVE_RATE_LIMITS = 0
        return
    message = str(exc).casefold()
    # Daily token budgets ("tokens per day (TPD)… Please try again in 48m") are
    # terminal for the run — refills only trickle in, so stop hammering the API.
    if "per day" in message or "tokens per day" in message or "tpd" in message:
        _DEGRADED = True
        _log.warning("LLM daily token quota exhausted; switching to degraded mode.")
        return
    # Transient minute-level throttles (OTPM) can pass after a couple of tries,
    # but a sustained streak means the minute window is gone too.
    _CONSECUTIVE_RATE_LIMITS += 1
    if _CONSECUTIVE_RATE_LIMITS >= _MAX_CONSECUTIVE_RATE_LIMITS:
        _DEGRADED = True
        _log.warning(
            "LLM rate-limited %d× in a row; switching to degraded mode.",
            _CONSECUTIVE_RATE_LIMITS,
        )


class LLMDegradedError(RuntimeError):
    """Raised (fast) once the LLM quota is exhausted for the current run."""


def _retry_delay(attempt: int, last_error: Exception | None) -> float:
    backoff = 2**attempt
    # Provider rate limits (e.g. output-tokens-per-minute on Groq on_demand)
    # need long enough to let the minute window reset, not just a fast retry.
    if isinstance(last_error, RateLimitError):
        backoff = max(backoff, 20.0 * attempt)
    return backoff


def _guard_degraded(model: str) -> None:
    if _is_degraded():
        raise LLMDegradedError(
            f"LLM quota exhausted (model={model}); the run is in degraded "
            "mode so remaining stages use deterministic fallbacks."
        )


def _raise_if_terminal(exc: Exception) -> None:
    """Raise immediately with the real provider reason for permanent
    rejections (retired model, bad key). This stops the retry storm: one
    dead-model failure costs 1 call, not retries x strategies per paper."""
    reason = _terminal_reason(exc)
    if reason is not None:
        raise LLMDegradedError(reason) from exc


async def check_llm_health() -> tuple[bool, str]:
    """Verify the configured model is actually served by the provider.

    A plain GET /models catches a retired model id or bad key in one call
    instead of discovering it after 40+ failed extraction attempts. Returns
    (ok, detail) and never raises — a failed check is itself the signal, and
    backend startup must not die when offline.
    """
    import httpx

    base = (settings.LLM_BASE_URL or "https://api.groq.com/openai/v1").rstrip("/")
    model = settings.LLM_MODEL
    try:
        async with httpx.AsyncClient(timeout=10.0) as http:
            resp = await http.get(
                f"{base}/models",
                headers={"Authorization": f"Bearer {settings.LLM_API_KEY or ''}"},
            )
    except Exception as exc:  # noqa: BLE001
        return False, f"could not reach LLM provider: {type(exc).__name__}: {exc}"
    if resp.status_code == 401:
        return False, "LLM provider rejected the API key (HTTP 401); check LLM_API_KEY"
    if resp.status_code != 200:
        return False, f"LLM provider /models returned HTTP {resp.status_code}"
    try:
        ids = {m.get("id") for m in resp.json().get("data", []) if isinstance(m, dict)}
    except Exception as exc:  # noqa: BLE001
        return False, f"could not parse LLM provider /models response: {exc}"
    if model in ids:
        return True, f"model {model} is available"
    sample = ", ".join(sorted(i for i in ids if i)[:6])
    return (
        False,
        (
            f"model {model} is NOT served by the provider "
            f"(it may be retired — check provider deprecations). "
            f"Live models include: {sample}"
        ),
    )


def _remember_final_failure(last_error: Exception | None) -> None:
    """Record a non-terminal total failure so stages can still report the
    real reason (not just "extraction failed") in the UI."""
    global _LAST_LLM_ERROR
    if _LAST_LLM_ERROR is None and last_error is not None:
        detail = f"{type(last_error).__name__}: {last_error}"
        _LAST_LLM_ERROR = detail[:400]
        _log.error("LLM call failed: %s", _LAST_LLM_ERROR)


class LLMClient:
    # Request-level timeout so a slow/unresponsive provider fails fast
    # instead of hanging the whole pipeline (and dropping the UI proxy).
    REQUEST_TIMEOUT = 60.0

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
    ):
        self.model = model or settings.LLM_MODEL
        self.base_url = base_url or settings.LLM_BASE_URL or "https://api.openai.com/v1"
        resolved_key = api_key or settings.LLM_API_KEY
        # A missing key surfaces as a confusing 401 "Incorrect API key"
        # from the provider, so call it out up front.
        if not resolved_key:
            _log.warning(
                "No LLM_API_KEY configured; LLM calls will fail with 401. "
                "Set LLM_API_KEY=<your key> in the repo .env file."
            )
        self.client = AsyncOpenAI(
            api_key=resolved_key or "dummy",
            base_url=self.base_url,
            timeout=self.REQUEST_TIMEOUT,
        )
        # Reasoning effort (gpt-oss/qwen3 on Groq): "low" keeps output-token
        # burn minimal for extraction/classification calls. Gate on the model
        # id — other providers 400 on unknown params.
        effort = reasoning_effort or settings.LLM_REASONING_EFFORT or ""
        self.reasoning_effort = effort.strip() or None

    def _extra_body(self) -> dict[str, Any] | None:
        if self.reasoning_effort and ("gpt-oss" in self.model or "qwen" in self.model):
            return {"reasoning_effort": self.reasoning_effort}
        return None

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any],
        max_tokens: int = 2048,
        temperature: float = 0.3,
        retries: int = 3,
        respect_circuit: bool = True,
    ) -> dict[str, Any]:
        """Request structured JSON, degrading gracefully across providers.

        Strategy chain (first success wins):
        1. Strict ``json_schema`` response format (best: guaranteed schema).
        2. Loose ``json_object`` mode + ``json.loads`` (for models without
           schema support, e.g. smaller Qwen/distill models on Groq).
        3. Plain completion + extract the first ``{...}`` block and parse it.

        ``respect_circuit=False`` is for the multi-model router: it manages
        per-model eligibility itself, so one model's quota must not trip the
        process-wide guard for the next model. Failure *reporting*
        (_note_llm_error) still runs either way.
        """
        import asyncio

        def _blocked() -> bool:
            return respect_circuit and _is_degraded()

        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            if respect_circuit:
                _guard_degraded(self.model)
            try:
                return await self._complete_json_schema(
                    messages, response_schema, max_tokens, temperature
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                _note_llm_error(exc)
                _raise_if_terminal(exc)
            if not _blocked():
                try:
                    return await self._complete_json_object(messages, max_tokens, temperature)
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    _note_llm_error(exc)
                    _raise_if_terminal(exc)
            if attempt < retries and not _blocked():
                await asyncio.sleep(_retry_delay(attempt, last_error))
        if respect_circuit:
            _guard_degraded(self.model)
        try:
            return await self._complete_json_raw(messages, max_tokens, temperature)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            _note_llm_error(exc)
            _raise_if_terminal(exc)
            if respect_circuit:
                _guard_degraded(self.model)
        _remember_final_failure(last_error)
        raise RuntimeError(
            f"LLM call failed after {retries} attempts (model={self.model}): "
            f"{type(last_error).__name__}: {last_error}"
        ) from last_error

    async def _complete_json_schema(
        self,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any],
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        import json

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[m for m in messages],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": response_schema},
            },
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=self.REQUEST_TIMEOUT,
            extra_body=self._extra_body(),
        )
        content = response.choices[0].message.content
        if content is None:
            raise ValueError("LLM returned empty content")
        return json.loads(content)

    async def _complete_json_object(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        import json

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[m for m in messages],
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=self.REQUEST_TIMEOUT,
            extra_body=self._extra_body(),
        )
        content = response.choices[0].message.content
        if content is None:
            raise ValueError("LLM returned empty content")
        return json.loads(content)

    async def _complete_json_raw(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        import json

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[m for m in messages],
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=self.REQUEST_TIMEOUT,
            extra_body=self._extra_body(),
        )
        content = response.choices[0].message.content or ""
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("LLM returned no JSON object")
        return json.loads(content[start : end + 1])

    async def complete_text(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.5,
        retries: int = 3,
        respect_circuit: bool = True,
    ) -> str:
        """Plain completion. ``respect_circuit=False`` is for the multi-model
        router (see complete_json)."""
        import asyncio

        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            if respect_circuit:
                _guard_degraded(self.model)
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[m for m in messages],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=self.REQUEST_TIMEOUT,
                    extra_body=self._extra_body(),
                )
                return response.choices[0].message.content or ""
            except OpenAIError as exc:
                last_error = exc
                _note_llm_error(exc)
                _raise_if_terminal(exc)
                if attempt < retries and not (respect_circuit and _is_degraded()):
                    await asyncio.sleep(_retry_delay(attempt, last_error))
        if respect_circuit:
            _guard_degraded(self.model)
        _remember_final_failure(last_error)
        raise RuntimeError(f"LLM call failed after {retries} attempts") from last_error
