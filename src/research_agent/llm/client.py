import asyncio
import itertools
import logging
import re
import threading
import time
from typing import Any
from urllib.parse import urlparse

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


# --- Throttle visibility -------------------------------------------------
# _throttle() can sleep for up to _MAX_BUCKET_WAIT_S on a single call, and a
# stage that is waiting looks exactly like a stage that has hung: the progress
# UI has no way to tell a 47s provider throttle from a 47s stall. These
# counters record the wait that actually happened so the API can surface it.
#
# This is deliberately NOT llm_degraded. A minute-level OTPM throttle is
# transient -- the window resets by itself and the run is healthy -- so
# folding it into the degraded flag would misreport a working run as a failed
# one. Kept as its own signal, per the degraded-vs-wait distinction.
_WAIT_LOCK = threading.Lock()
_WAIT_TOTAL_S = 0.0
_WAIT_CALLS = 0
_WAIT_BY_RUN: dict[str, float] = {}

# Union of wait intervals, per run and process-wide.
#
# `_WAIT_TOTAL_S` sums sleeps, which is not a time you can compare against wall
# clock: extraction runs 12 papers concurrently, so twelve tasks sleeping 60s
# each consume 60s of elapsed time, not 720s. Summed wait answers "how much
# budget was spent waiting"; the union answers "how much of the run looked
# stalled", which is the number that matters when asking what to optimise.
# Keyed by run id, plus `_PROCESS` for the cross-run view.
_PROCESS = "__process__"
_UNION_BY_RUN: dict[str, float] = {}
_ACTIVE_BY_RUN: dict[str, int] = {}
_UNION_START_BY_RUN: dict[str, float] = {}


def _begin_locked(key: str, now: float) -> None:
    """Open a wait interval for `key`. Caller must hold `_WAIT_LOCK`."""
    active = _ACTIVE_BY_RUN.get(key, 0)
    if active == 0:
        _UNION_START_BY_RUN[key] = now
    _ACTIVE_BY_RUN[key] = active + 1


def _end_locked(key: str, now: float) -> None:
    """Close one wait interval for `key`. Caller must hold `_WAIT_LOCK`."""
    active = _ACTIVE_BY_RUN.get(key, 0)
    if active <= 0:
        return
    if active == 1:
        start = _UNION_START_BY_RUN.pop(key, now)
        _UNION_BY_RUN[key] = _UNION_BY_RUN.get(key, 0.0) + (now - start)
        _ACTIVE_BY_RUN.pop(key, None)
    else:
        _ACTIVE_BY_RUN[key] = active - 1


def begin_throttle_wait() -> str | None:
    """Open a throttled-wall interval and return the run id it belongs to.

    The run id is captured once here and passed back to ``end_throttle_wait``,
    rather than re-read at the end: the two must name the same key even if the
    contextvar is cleared while the call is in flight.
    """
    from research_agent.storage.db import current_run_id

    run_id = current_run_id()
    now = time.monotonic()
    with _WAIT_LOCK:
        _begin_locked(_PROCESS, now)
        if run_id:
            _begin_locked(run_id, now)
    return run_id


def end_throttle_wait(run_id: str | None) -> None:
    """Close the interval opened by ``begin_throttle_wait``."""
    now = time.monotonic()
    with _WAIT_LOCK:
        _end_locked(_PROCESS, now)
        if run_id:
            _end_locked(run_id, now)


def token_bucket_throttled_total() -> float:
    """Process-wide wall seconds during which at least one call was waiting."""
    with _WAIT_LOCK:
        return _UNION_BY_RUN.get(_PROCESS, 0.0)


def token_bucket_throttled_for_run(run_id: str | None) -> float:
    """Wall seconds this run looked stalled: ≥1 of its calls was sleeping.

    Returns 0.0 for an unknown run rather than falling back to the process
    total -- a caller reading a specific job wants that job's number, and a
    substituted process figure would silently overstate it.
    """
    if run_id is None:
        return token_bucket_throttled_total()
    with _WAIT_LOCK:
        return _UNION_BY_RUN.get(run_id, 0.0)


def _note_throttle_wait(seconds: float) -> None:
    """Record one throttle sleep. Attributed to the bound run when there is one."""
    global _WAIT_TOTAL_S, _WAIT_CALLS
    # Imported lazily: this module is the bottom of the import graph (the router
    # imports it), so it must not pull storage in at module scope.
    from research_agent.storage.db import current_run_id

    run_id = current_run_id()
    with _WAIT_LOCK:
        _WAIT_TOTAL_S += seconds
        _WAIT_CALLS += 1
        if run_id:
            _WAIT_BY_RUN[run_id] = _WAIT_BY_RUN.get(run_id, 0.0) + seconds


def token_bucket_wait_total() -> float:
    """Seconds this process has spent sleeping in the token bucket, all runs."""
    with _WAIT_LOCK:
        return _WAIT_TOTAL_S


def token_bucket_wait_calls() -> int:
    """How many calls have been paced by the token bucket, all runs."""
    with _WAIT_LOCK:
        return _WAIT_CALLS


def token_bucket_wait_for_run(run_id: str | None) -> float:
    """Seconds this one run spent sleeping in the token bucket.

    Falls back to the process total when no run is bound, so a caller polling a
    job always gets a number rather than a misleading zero.
    """
    with _WAIT_LOCK:
        if run_id is None:
            return _WAIT_TOTAL_S
        return _WAIT_BY_RUN.get(run_id, 0.0)


def reset_token_bucket_stats() -> None:
    """Clear the counters. For tests and for measuring one run in isolation."""
    global _WAIT_TOTAL_S, _WAIT_CALLS
    with _WAIT_LOCK:
        _WAIT_TOTAL_S = 0.0
        _WAIT_CALLS = 0
        _WAIT_BY_RUN.clear()
        _UNION_BY_RUN.clear()
        _ACTIVE_BY_RUN.clear()
        _UNION_START_BY_RUN.clear()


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
    # Minute-level OTPM throttles are transient — the minute window resets
    # within ~60s and the router applies bounded backoff — so a streak must
    # NOT degrade the whole run (that produced healthy runs mislabelled
    # "metadata-only"). Only the daily token budget is genuinely terminal.
    _CONSECUTIVE_RATE_LIMITS += 1
    if _CONSECUTIVE_RATE_LIMITS >= _MAX_CONSECUTIVE_RATE_LIMITS:
        _log.warning(
            "LLM rate-limited %d× in a row (minute OTPM bucket); run stays "
            "healthy — the router backs off. Not degraded unless the daily "
            "token quota ('tokens per day') is spent.",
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
    # A wait-or-spill signal is routing information: it must escape the
    # client's own retries/wrapping untouched so the router can hand the call
    # to the next provider without retry/cooldown/ineligibility.
    if isinstance(exc, BucketSpillRequired):
        raise exc
    reason = _terminal_reason(exc)
    if reason is not None:
        raise LLMDegradedError(reason) from exc


# Models that reject ``response_format`` outright, learned once per process.
# OpenRouter's ``:free`` tiers advertise neither json_schema nor json_object,
# and the anonymous daily free allowance is only 50 requests -- so rediscovering
# that per call would spend six rejected requests per structured call and
# exhaust the whole day's budget on 400s alone.
_NO_RESPONSE_FORMAT: set[str] = set()

_UNSUPPORTED_FORMAT_MARKERS = (
    "not support",
    "unsupported",
    "does not support",
    "not allowed",
    "unrecognized",
    "unknown",
    "invalid",
)


def is_response_format_unsupported(exc: Exception) -> bool:
    """True when the provider refused the request *because of* response_format.

    Deliberately narrow: a 400 that merely mentions the word (e.g. a schema
    validation complaint) must not disable structured output for the model.
    """
    text = str(exc).lower()
    if not any(t in text for t in ("response_format", "json_schema", "json_object")):
        return False
    return any(t in text for t in _UNSUPPORTED_FORMAT_MARKERS)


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


_DEGENERATION_REPEAT_RUN = 4
# Measured separation on this codebase's real payloads: legitimate structured
# output (8 relationships, 6 themes, a full extraction) scores 0.022-0.025,
# while the observed `ellsellsells...` loop scores 0.213-0.222. 0.12 sits in
# that gap with ~5x margin on both sides.
_DEGENERATION_MAX_RATIO = 0.12
_DEGENERATION_CHUNK = 4
_DEGENERATION_STRIDE = 2
_DEGENERATION_MIN_CHARS = 80


def _max_repeat_ratio(items: list[str]) -> float:
    counts: dict[str, int] = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    return max(counts.values()) / len(items)


def _is_degenerate(content: str) -> bool:
    """True when model output collapsed into a repeated-token loop.

    Reasoning models left to run unbounded occasionally emit text like
    ``ellsellsellsells where,ellsellsellsells deepellsellsells...``. That is
    well-formed enough to reach the validator, where every field fails
    grounding and the whole stage is discarded -- so a runaway generation
    silently became "no relationships found" instead of "this model failed".
    Raising here instead makes it an ordinary retryable call failure, so the
    router falls through to the next model.

    Measured over overlapping character n-grams rather than whitespace tokens,
    because the loop usually runs *inside* a word and ``ellsells`` never
    appears twice as a token.
    """
    if len(content) < _DEGENERATION_MIN_CHARS:
        return False

    chunks = [
        content[i : i + _DEGENERATION_CHUNK]
        for i in range(0, len(content) - _DEGENERATION_CHUNK, _DEGENERATION_STRIDE)
    ]
    if chunks and _max_repeat_ratio(chunks) > _DEGENERATION_MAX_RATIO:
        return True

    words = content.split()
    if len(words) < 16 * _DEGENERATION_REPEAT_RUN:
        return False
    run = best = 1
    for prev, word in itertools.pairwise(words):
        run = run + 1 if word == prev else 1
        best = max(best, run)
    return best >= _DEGENERATION_REPEAT_RUN


def _extract_json_payload(content: str) -> dict:
    """Pull the first complete JSON value out of free-form model text.

    This is the last resort for models that support neither json_schema nor
    json_object -- the ``:free`` OpenRouter tiers, for one, which advertise
    neither. Matching is done with a depth counter rather than
    ``find("{") .. rfind("}")``: a bare top-level *array* would have that
    slice run from the first inner object to the last, producing
    ``{...},{...}``, which is not JSON. Every stage that renders structured
    output now asks for an object wrapping a named array, so the counter is
    what makes a well-behaved answer parse instead of failing as malformed.
    """
    import json

    if _is_degenerate(content):
        raise ValueError(
            "LLM returned degenerate output (repeated-token loop); "
            "retrying on another model"
        )

    start = -1
    for i, ch in enumerate(content):
        if ch in "{[":
            start = i
            break
    if start == -1:
        raise ValueError("LLM returned no JSON object")

    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(content)):
        ch = content[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return json.loads(content[start : i + 1])
    raise ValueError("LLM returned truncated JSON")


# Measured from the x-ratelimit-* headers on Groq's free tier: 8,000 tokens per
# minute, and one full-text extraction costs ~7.5k (prompt + completion). Firing
# the 12-paper extraction pool in parallel therefore trips the limit immediately
# and every paper burns 20s+ of backoff instead. Pacing requests keeps the whole
# pool at the 12-paper corpus size the pipeline is configured for.
_TPM_BY_HOST: dict[str, int] = {"api.groq.com": 8_000}
_TOKEN_BUCKETS: dict[str, "_TokenBucket"] = {}
# ~4 characters per token is close enough for budgeting; under-reserving is
# corrected by the provider's own 429, over-reserving only costs a little wall
# clock.
_CHARS_PER_TOKEN = 4
# Ceiling on a single wait, so a pathological reservation cannot hang a stage.
_MAX_BUCKET_WAIT_S = 120.0
# Reset-duration values arrive as "7.66s", "2m59.56s", "120ms".
_DURATION_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|m|s)")


class BucketSpillRequired(Exception):
    """Raised by ``_throttle`` when this provider's budget is drained beyond the
    spill threshold (``LLM_SPILL_WAIT_S``) and a later provider is configured.

    This is routing information, not a failure: the router hands the call to the
    next provider without retry, backoff, or marking the model ineligible, and
    the spilled provider's bucket is left uncharged because the call never
    reached it.
    """

    def __init__(self, wait_s: float, host: str):
        self.wait_s = wait_s
        self.host = host
        super().__init__(
            f"provider {host} token budget drained beyond spill threshold "
            f"(would wait {wait_s:.1f}s); routing to the next provider"
        )


def _header_float(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _header_seconds(value: str | None) -> float | None:
    """Parse a rate-limit reset-duration header into seconds."""
    if not value:
        return None
    total = 0.0
    found = False
    for num, unit in _DURATION_TOKEN_RE.findall(value):
        found = True
        if unit == "ms":
            total += float(num) / 1000.0
        elif unit == "m":
            total += float(num) * 60.0
        else:
            total += float(num)
    return total if found else None


async def _chat_completion(raw_client: Any, kwargs: dict) -> tuple[Any, dict[str, str]]:
    """Send one chat completion; return (parsed_response, response_headers).

    Uses the SDK's raw-response accessor so a provider's rate-limit headers
    (Groq sends them on every response) reach the caller for token-budget
    reconciliation. Falls back to plain ``create()`` and empty headers when the
    client does not expose ``with_raw_response`` — local proxies, and the fakes
    used in tests.
    """
    # The real SDK exposes with_raw_response at the *class* level. A MagicMock
    # (tests) auto-creates any attribute on the instance, so an instance-level
    # hasattr would misread a fake as raw and then await a non-awaitable. The
    # class-level check keeps fakes on the plain create() path while the real
    # client gets header access.
    if hasattr(type(raw_client), "with_raw_response"):
        resp = await raw_client.with_raw_response.create(**kwargs)
        parsed = resp.parse() if hasattr(resp, "parse") else resp
        headers: dict[str, str] = {}
        try:
            for k, v in (resp.headers or {}).items():
                headers[str(k).lower()] = str(v)
        except Exception:  # noqa: BLE001 — header drift must not fail a call
            headers = {}
        return parsed, headers
    parsed = await raw_client.create(**kwargs)
    return parsed, {}


class _TokenBucket:
    """Process-wide tokens-per-minute budget for one provider account."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.available = float(capacity)
        self.updated = time.monotonic()
        # Refill rate per second. Starts as the naive capacity/60 constant and
        # is re-anchored to the provider's own headers by reconcile() when they
        # are present.
        self.rate_per_s = capacity / 60.0

    def reserve(self, tokens: float) -> float:
        """Take `tokens` from the budget, returning seconds to wait first."""
        self.refill()
        need = tokens - self.available
        if need <= 0:
            self.available -= tokens
            return 0.0
        wait = min(need / self.rate_per_s, _MAX_BUCKET_WAIT_S)
        # Charge the tokens either way: waiting for a reset window still costs
        # this call a slot, so callers cannot escape pacing by asking twice.
        self.available = max(0.0, self.available - tokens)
        self.updated = time.monotonic()
        return wait

    def wait_for(self, tokens: float) -> float:
        """How long ``reserve()`` would park this call, WITHOUT charging.

        Enables wait-or-spill: a call that would wait longer than the spill
        threshold is routed to another provider, which never sees the request,
        so this provider's budget must not be debited. Only ``reserve()``
        mutates the bucket; ``wait_for()`` only reads (after refill).
        """
        self.refill()
        need = tokens - self.available
        if need <= 0:
            return 0.0
        return min(need / self.rate_per_s, _MAX_BUCKET_WAIT_S)

    def reconcile(
        self,
        remaining: float | None,
        reset_s: float | None,
        limit: int | None,
    ) -> None:
        """Re-anchor the bucket to the provider's authoritative budget headers.

        The static estimate over-books badly: an extraction reserves
        chars/4 + max_tokens (~12k tokens) against an 8k/minute budget, so after
        one call the bucket believes it is drained and keeps pacing ~30s even
        once the window has long refilled. Providers like Groq report the *real*
        remaining tokens, seconds-until-reset, and TPM limit on every response;
        this snapshot replaces the phantom deficit with the server's own
        accounting. Absent headers (non-Groq providers) leave the bucket alone.
        """
        now = time.monotonic()
        if limit is not None and limit > 0:
            self.capacity = max(1, int(limit))
        if remaining is not None:
            remaining = max(0.0, float(remaining))
            if remaining <= self.capacity:
                self.available = remaining
                self.updated = now
        if reset_s is not None and reset_s > 0 and remaining is not None:
            # Linear refill over the reset window: the provider refills the
            # gap between what's left and the limit during `reset_s` seconds.
            rate = (self.capacity - min(remaining, self.capacity)) / reset_s
            if rate >= 0.0:
                self.rate_per_s = rate

    def refill(self) -> None:
        now = time.monotonic()
        self.available = min(
            self.capacity, self.available + (now - self.updated) * self.rate_per_s
        )
        self.updated = now


def _estimate_tokens(messages: list[dict[str, str]], max_tokens: int) -> int:
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    return chars // _CHARS_PER_TOKEN + max_tokens


class LLMClient:
    # Request-level timeout so a slow/unresponsive provider fails fast
    # instead of hanging the whole pipeline (and dropping the UI proxy).
    # Configurable via LLM_REQUEST_TIMEOUT for slow tiers/providers.
    REQUEST_TIMEOUT: float = settings.LLM_REQUEST_TIMEOUT

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        spill_after_s: float | None = None,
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
        # Wait-or-spill: when set, a call that would wait past this many
        # seconds in the token bucket raises BucketSpillRequired instead, so
        # the router can hand it to a later-configured provider. Only set when
        # a spill target actually exists.
        self.spill_after_s = spill_after_s
        # Per-call throttle attribution: the actual (or avoided, for a spill)
        # wait in ms from the last _throttle, read by the router into
        # llm_call_log.bucket_wait_ms.
        self.last_throttle_wait_ms = 0

    def _reconcile_bucket(self, headers: dict[str, str]) -> None:
        """Feed the provider's rate-limit headers back into this host's bucket."""
        bucket = _TOKEN_BUCKETS.get(urlparse(self.base_url).netloc)
        if bucket is None:
            return
        bucket.reconcile(
            _header_float(headers.get("x-ratelimit-remaining-tokens")),
            _header_seconds(headers.get("x-ratelimit-reset-tokens")),
            _header_float(headers.get("x-ratelimit-limit-tokens")),
        )

    def _extra_body(self) -> dict[str, Any] | None:
        """Provider-specific request extras, merged into a single body.

        Nemotron is a reasoning model. Left on, it spends most of the token
        budget on ``reasoning_content`` and can return an *empty* ``content``
        once that budget is gone -- which surfaces as "LLM returned no JSON
        object" even though the HTTP call returned 200. Turning thinking off
        makes structured output both reliable and far cheaper: the same reply
        measured 278 completion tokens with it on versus 25 with it off.
        """
        body: dict[str, Any] = {}
        # Reasoning effort (gpt-oss/qwen3 on Groq): "low" keeps output-token
        # burn minimal for extraction/classification calls. Gate on the model
        # id — other providers 400 on unknown params.
        if self.reasoning_effort and ("gpt-oss" in self.model or "qwen" in self.model):
            body["reasoning_effort"] = self.reasoning_effort
        if "nemotron" in self.model:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return body or None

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
        3. Plain completion + extract the first complete JSON value and parse it.

        Steps 1-2 are skipped for a model that has already been seen to reject
        ``response_format`` (the ``:free`` tiers), and step 3 is then retried,
        so such a model costs one request per call instead of seven.

        ``respect_circuit=False`` is for the multi-model router: it manages
        per-model eligibility itself, so one model's quota must not trip the
        process-wide guard for the next model. Failure *reporting*
        (_note_llm_error) still runs either way.
        """
        import asyncio

        def _blocked() -> bool:
            return respect_circuit and _is_degraded()

        last_error: Exception | None = None
        # A model already known to reject response_format goes straight to raw
        # extraction: one request instead of retries x 2 rejected ones.
        structured_ok = self.model not in _NO_RESPONSE_FORMAT
        for attempt in range(1, retries + 1):
            if respect_circuit:
                _guard_degraded(self.model)
            if structured_ok:
                try:
                    return await self._complete_json_schema(
                        messages, response_schema, max_tokens, temperature
                    )
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    _note_llm_error(exc)
                    _raise_if_terminal(exc)
                    if is_response_format_unsupported(exc):
                        _NO_RESPONSE_FORMAT.add(self.model)
                        structured_ok = False
                if not _blocked():
                    try:
                        return await self._complete_json_object(messages, max_tokens, temperature)
                    except Exception as exc:  # noqa: BLE001
                        last_error = exc
                        _note_llm_error(exc)
                        _raise_if_terminal(exc)
                        if is_response_format_unsupported(exc):
                            _NO_RESPONSE_FORMAT.add(self.model)
                            structured_ok = False
            if attempt < retries and not _blocked():
                await asyncio.sleep(_retry_delay(attempt, last_error))
        if respect_circuit:
            _guard_degraded(self.model)
        for attempt in range(1, retries + 1):
            try:
                return await self._complete_json_raw(messages, max_tokens, temperature)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                _note_llm_error(exc)
                _raise_if_terminal(exc)
                if attempt < retries and not _blocked():
                    await asyncio.sleep(_retry_delay(attempt, last_error))
        _remember_final_failure(last_error)
        raise RuntimeError(
            f"LLM call failed after {retries} attempts (model={self.model}): "
            f"{type(last_error).__name__}: {last_error}"
        ) from last_error

    async def _throttle(self, messages: list[dict[str, str]], max_tokens: int) -> None:
        """Pace this call against the provider's tokens-per-minute budget.

        No-op for providers without a measured free-tier ceiling: the point is to
        stop the extraction pool from stampeding a limit it cannot recover from
        quickly, not to slow down providers that do not need it.

        When ``spill_after_s`` is set and the wait would exceed it, raises
        :class:`BucketSpillRequired` instead of sleeping so the router can hand
        the call to a later provider — a drained primary budget should not park
        a run for minutes at a time when a fallback key exists.
        """
        self.last_throttle_wait_ms = 0
        host = urlparse(self.base_url).netloc
        capacity = _TPM_BY_HOST.get(host)
        if not capacity:
            return
        bucket = _TOKEN_BUCKETS.get(host)
        if bucket is None:
            bucket = _TOKEN_BUCKETS[host] = _TokenBucket(capacity)
        tokens = _estimate_tokens(messages, max_tokens)
        wait = bucket.wait_for(tokens)
        if wait <= 0:
            return
        if self.spill_after_s is not None and wait > self.spill_after_s:
            # Route the call elsewhere instead of parking it here. Not charged:
            # this provider never sees the request, and reconcile() re-anchors
            # the bucket against the server's headers anyway.
            self.last_throttle_wait_ms = int(wait * 1000)
            raise BucketSpillRequired(wait, host)
        bucket.reserve(tokens)
        self.last_throttle_wait_ms = int(wait * 1000)
        _note_throttle_wait(wait)
        _log.info("Pacing LLM call to %s: waiting %.1fs for its token budget", host, wait)
        # Bracket the sleep so the union of overlapping waits can be
        # measured. `finally`, because a cancelled task must not leave a
        # phantom waiter holding the interval open forever.
        throttled_run = begin_throttle_wait()
        try:
            await asyncio.sleep(wait)
        finally:
            end_throttle_wait(throttled_run)

    async def _complete_json_schema(
        self,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any],
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        import json
        await self._throttle(messages, max_tokens)

        parsed, headers = await _chat_completion(
            self.client.chat.completions,
            {
                "model": self.model,
                "messages": [m for m in messages],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "response", "schema": response_schema},
                },
                "max_tokens": max_tokens,
                "temperature": temperature,
                "timeout": self.REQUEST_TIMEOUT,
                "extra_body": self._extra_body(),
            },
        )
        self._reconcile_bucket(headers)
        content = parsed.choices[0].message.content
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
        await self._throttle(messages, max_tokens)

        parsed, headers = await _chat_completion(
            self.client.chat.completions,
            {
                "model": self.model,
                "messages": [m for m in messages],
                "response_format": {"type": "json_object"},
                "max_tokens": max_tokens,
                "temperature": temperature,
                "timeout": self.REQUEST_TIMEOUT,
                "extra_body": self._extra_body(),
            },
        )
        self._reconcile_bucket(headers)
        content = parsed.choices[0].message.content
        if content is None:
            raise ValueError("LLM returned empty content")
        return json.loads(content)

    async def _complete_json_raw(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        await self._throttle(messages, max_tokens)

        parsed, headers = await _chat_completion(
            self.client.chat.completions,
            {
                "model": self.model,
                "messages": [m for m in messages],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "timeout": self.REQUEST_TIMEOUT,
                "extra_body": self._extra_body(),
            },
        )
        self._reconcile_bucket(headers)
        content = parsed.choices[0].message.content or ""
        return _extract_json_payload(content)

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
