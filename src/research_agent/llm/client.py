import logging
from typing import Any

from openai import AsyncOpenAI, OpenAIError, RateLimitError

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


def _is_degraded() -> bool:
    return _DEGRADED


def is_llm_degraded() -> bool:
    """Public read of the process-wide degraded flag (quota exhausted). Lets
    the API warn before a run starts and label metadata-only runs in the UI."""
    return _DEGRADED


def reset_llm_availability() -> None:
    """Call once at the start of a research run so a previous run's quota
    exhaustion doesn't leak into (and needlessly degrade) the next one."""
    global _DEGRADED, _CONSECUTIVE_RATE_LIMITS
    _DEGRADED = False
    _CONSECUTIVE_RATE_LIMITS = 0


def _note_llm_error(exc: Exception) -> None:
    global _DEGRADED, _CONSECUTIVE_RATE_LIMITS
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


class LLMClient:
    # Request-level timeout so a slow/unresponsive provider fails fast
    # instead of hanging the whole pipeline (and dropping the UI proxy).
    REQUEST_TIMEOUT = 60.0

    def __init__(
        self, model: str | None = None, base_url: str | None = None, api_key: str | None = None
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

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any],
        max_tokens: int = 2048,
        temperature: float = 0.3,
        retries: int = 3,
    ) -> dict[str, Any]:
        """Request structured JSON, degrading gracefully across providers.

        Strategy chain (first success wins):
        1. Strict ``json_schema`` response format (best: guaranteed schema).
        2. Loose ``json_object`` mode + ``json.loads`` (for models without
           schema support, e.g. smaller Qwen/distill models on Groq).
        3. Plain completion + extract the first ``{...}`` block and parse it.
        """
        import asyncio

        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            _guard_degraded(self.model)
            try:
                return await self._complete_json_schema(
                    messages, response_schema, max_tokens, temperature
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                _note_llm_error(exc)
            if not _is_degraded():
                try:
                    return await self._complete_json_object(messages, max_tokens, temperature)
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    _note_llm_error(exc)
            if attempt < retries and not _is_degraded():
                await asyncio.sleep(_retry_delay(attempt, last_error))
        _guard_degraded(self.model)
        try:
            return await self._complete_json_raw(messages, max_tokens, temperature)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            _note_llm_error(exc)
            _guard_degraded(self.model)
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
    ) -> str:
        import asyncio

        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            _guard_degraded(self.model)
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[m for m in messages],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=self.REQUEST_TIMEOUT,
                )
                return response.choices[0].message.content or ""
            except OpenAIError as exc:
                last_error = exc
                _note_llm_error(exc)
                if attempt < retries and not _is_degraded():
                    await asyncio.sleep(_retry_delay(attempt, last_error))
        _guard_degraded(self.model)
        raise RuntimeError(f"LLM call failed after {retries} attempts") from last_error
