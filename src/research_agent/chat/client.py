"""The research-chat model caller.

A small, self-contained provider client owned by the chat feature. It mirrors
the pipeline's proven plumbing — a tokens-per-minute bucket and the per-model
thinking gate — but is deliberately decoupled from it: this module never
imports ``llm.router``, never reads the pipeline's bucket, never writes
``llm_call_log``, and can never set ``llm_degraded``. A user's question burns
chat quota and chat latency only.

Failure is returned, never raised: ``chat_completion`` always yields a
``ChatCallResult``; the service decides what a failure means for the user
(``unavailable`` with a machine-readable reason).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

import httpx

from research_agent.config.settings import settings

_log = logging.getLogger(__name__)

# Repeat-character-n-gram degeneracy gate, same ratio as the pipeline client
# (the gpt-oss family loops on big schemas; chat still asks for JSON).
_DEGENERATION_CHUNK = 4
_DEGENERATION_STRIDE = 2
_DEGENERATION_MAX_RATIO = 0.12
_DEGENERATION_MIN_CHARS = 80

# Chat budget, wholly separate from the pipeline's Groq bucket. Answers are
# ~512 tokens; these defaults pace a handful of questions/minute without ever
# parking a user for minutes (unlike extraction, chat is interactive).
_CHAT_BUCKET_CAPACITY = 4000
_CHAT_BUCKET_RATE_PER_MIN = 2000

# A short chat request that would wait longer than this is dropped rather than
# sat there; the fallback model chain is tried instead.
_CHAT_MAX_BUCKET_WAIT_S = 5.0


class _ChatTokenBucket:
    """Per-host tokens-per-minute budget for the chat provider.

    A distinct instance from the pipeline's bucket by construction: it lives in
    this module and is keyed on the chat base URL, so a chat question can never
    debit (or be debited by) the run pipeline's Groq budget.
    """

    def __init__(self, capacity: float, rate_per_min: float) -> None:
        self.capacity = float(capacity)
        self.available = float(capacity)
        self.rate_per_s = float(rate_per_min) / 60.0
        self.updated = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self.updated
        if elapsed > 0:
            self.available = min(self.capacity, self.available + elapsed * self.rate_per_s)
            self.updated = now

    def reserve(self, tokens: float) -> float:
        """Take ``tokens`` from the budget, returning seconds to wait first.

        Charges regardless, exactly like the pipeline bucket: asking twice must
        not escape pacing.
        """
        self._refill()
        need = tokens - self.available
        if need <= 0:
            self.available -= tokens
            return 0.0
        wait = min(need / self.rate_per_s, _CHAT_MAX_BUCKET_WAIT_S)
        self.available = max(0.0, self.available - tokens)
        self.updated = time.monotonic()
        return wait


_buckets: dict[str, _ChatTokenBucket] = {}


def _bucket_for(base_url: str) -> _ChatTokenBucket:
    bucket = _buckets.get(base_url)
    if bucket is None:
        bucket = _ChatTokenBucket(_CHAT_BUCKET_CAPACITY, _CHAT_BUCKET_RATE_PER_MIN)
        _buckets[base_url] = bucket
    return bucket


@dataclass
class ChatCallResult:
    """Outcome of a chat model call. ``content`` None means it failed.

    ``category`` is a coarse machine-readable tag (``timeout``,
    ``rate_limited``, ``auth_or_config``, ``provider_unavailable``,
    ``malformed``) so the service can route messaging without parsing prose.
    """

    content: str | None
    model: str
    error: str | None = None
    category: str | None = None
    latency_ms: int | None = None


def _is_degenerate(text: str) -> bool:
    if len(text) < _DEGENERATION_MIN_CHARS:
        return False
    ngrams: dict[tuple[str, ...], int] = {}
    step = _DEGENERATION_CHUNK
    for i in range(0, len(text) - step + 1, _DEGENERATION_STRIDE):
        key = tuple(text[i : i + step])
        ngrams[key] = ngrams.get(key, 0) + 1
    total = sum(ngrams.values())
    if not total:
        return False
    return max(ngrams.values()) / total > _DEGENERATION_MAX_RATIO


def _request_body(model: str, messages: list[dict], max_tokens: int) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }
    # Per-model thinking gate, mirroring the pipeline client. Chat answers are
    # short; a reasoning preamble is pure latency here, and the nemotron gate
    # was latency-verified for this exact pair of models (super ~1.1s with the
    # gate on; gpt-oss ~2.0s with reasoning_effort=low).
    if "nemotron" in model:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif "gpt-oss" in model or "qwen" in model:
        body["reasoning_effort"] = "low"
    return body


async def _single_call(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
) -> ChatCallResult:
    started = time.monotonic()
    timeout = httpx.Timeout(settings.CHAT_REQUEST_TIMEOUT)
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{base_url}/chat/completions",
                json=_request_body(model, messages, max_tokens),
                headers=headers,
            )
    except httpx.TimeoutException:
        return ChatCallResult(None, model, "chat provider timed out", "timeout")
    except httpx.HTTPError as exc:
        return ChatCallResult(
            None, model, f"chat provider transport error: {exc}", "provider_unavailable"
        )
    latency_ms = round((time.monotonic() - started) * 1000)
    if resp.status_code == 429:
        return ChatCallResult(None, model, "chat provider rate-limited this request", "rate_limited", latency_ms)
    if resp.status_code >= 400:
        # A snippet for diagnosis only; never echo an API key even if a broken
        # gateway echoes one back.
        detail = (resp.text or "")[:200].replace(api_key, "[REDACTED]")
        return ChatCallResult(
            None,
            model,
            f"chat provider HTTP {resp.status_code}: {detail}",
            "provider_unavailable",
            latency_ms,
        )
    try:
        data = resp.json()
    except ValueError:
        return ChatCallResult(None, model, "chat provider returned non-JSON body", "malformed", latency_ms)
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return ChatCallResult(None, model, "chat provider returned no content", "malformed", latency_ms)
    if content is None or not str(content).strip():
        return ChatCallResult(None, model, "chat provider returned empty content", "malformed", latency_ms)
    return ChatCallResult(str(content).strip(), model, latency_ms=latency_ms)


async def chat_completion(
    messages: list[dict], *, max_tokens: int | None = None
) -> ChatCallResult:
    """Ask the chat model chain, walking fallback models on failure.

    Returns the first non-degenerate completion. ``rate_limited`` moves
    straight to the next configured model (the fallback exists for that); other
    failures get one short pause before the fallback. When every candidate
    fails, the last error is returned — never raised.
    """
    base_url = settings.chat_base_url
    api_key = settings.chat_api_key
    if not base_url or not api_key:
        return ChatCallResult(
            None,
            settings.CHAT_MODEL,
            "chat provider not configured (missing CHAT_BASE_URL/CHAT_API_KEY)",
            "auth_or_config",
        )
    max_tokens = max_tokens or settings.CHAT_MAX_OUTPUT_TOKENS
    bucket = _bucket_for(base_url)
    wait = bucket.reserve(max_tokens)
    if wait > 0:
        _log.debug("chat bucket pacing %.1fs for %s", wait, base_url)
        await asyncio.sleep(wait)

    last: ChatCallResult | None = None
    for model in settings.chat_model_chain:
        result = await _single_call(base_url, api_key, model, messages, max_tokens)
        if result.content is not None and not _is_degenerate(result.content):
            return result
        last = result
        if result.category == "rate_limited":
            continue
        await asyncio.sleep(0.5)
    error = (last.error if last and last.error else "all chat models failed")
    return ChatCallResult(
        None,
        last.model if last else settings.CHAT_MODEL,
        error,
        last.category if last else None,
    )