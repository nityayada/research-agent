"""Unit tests for run-scoped stage timing and provider throttle visibility.

Two things are being measured here, and they are deliberately kept apart:

* ``utils.timing`` -- where wall clock went inside a run.
* ``llm.client`` token-bucket waits -- how long the run spent asleep waiting
  for the provider's minute budget.

The separation matters. A throttle wait is transient and the run is healthy, so
folding it into ``llm_degraded`` would report a working run as broken. There is
a test below that pins exactly that boundary.
"""

import pytest

from research_agent.llm import client as llm_client
from research_agent.llm.client import (
    _TOKEN_BUCKETS,
    LLMClient,
    _note_throttle_wait,
    reset_token_bucket_stats,
    token_bucket_wait_calls,
    token_bucket_wait_for_run,
    token_bucket_wait_total,
)
from research_agent.storage.db import reset_current_run_id, set_current_run_id
from research_agent.utils import timing


@pytest.fixture(autouse=True)
def _clean_timing():
    """Start and finish every timing test from a known-empty state.

    Also pins the run binding to None. The run id is a ContextVar, and other
    modules bind it for the duration of a run; without clearing it here a
    leaked value from an earlier test would silently attribute this test's
    timings to an unrelated run. In production ``_bound_to_run`` always sets it,
    so this is purely about not inheriting another test's context.
    """
    timing.reset()
    reset_token_bucket_stats()
    _TOKEN_BUCKETS.clear()
    unbound = set_current_run_id(None)
    try:
        yield
    finally:
        reset_current_run_id(unbound)
        timing.reset()
        reset_token_bucket_stats()
        _TOKEN_BUCKETS.clear()


def _bind(run_id: str):
    return set_current_run_id(run_id)


# --- utils.timing ---------------------------------------------------------


def test_record_accumulates_per_run():
    token = _bind("run-a")
    try:
        timing.record("pdf_parse", 1.5)
        timing.record("pdf_parse", 0.5)
    finally:
        reset_current_run_id(token)

    snap = timing.snapshot("run-a")
    assert snap["stage_ms"]["pdf_parse"] == 2000
    assert snap["stage_count"]["pdf_parse"] == 2


def test_runs_do_not_bleed_into_each_other():
    token_a = _bind("run-a")
    timing.record("citations", 4.0)
    reset_current_run_id(token_a)

    token_b = _bind("run-b")
    timing.record("citations", 1.0)
    reset_current_run_id(token_b)

    assert timing.snapshot("run-a")["stage_ms"]["citations"] == 4000
    assert timing.snapshot("run-b")["stage_ms"]["citations"] == 1000


def test_record_paper_keeps_per_paper_and_rolls_up():
    token = _bind("run-p")
    try:
        timing.record_paper("extract", "2501.0001", 30.0)
        timing.record_paper("extract", "2501.0002", 20.0)
        timing.record_paper("extract", "2501.0001", 2.0)
    finally:
        reset_current_run_id(token)

    snap = timing.snapshot("run-p")
    by_paper = snap["stage_ms_by_paper"]["extract"]
    # 30s + 2s for the first paper, 20s for the second.
    assert by_paper["2501.0001"] == 32000
    assert by_paper["2501.0002"] == 20000
    # The aggregate agrees with the per-paper view rather than diverging.
    assert snap["stage_ms"]["extract"] == 52000
    assert snap["stage_count"]["extract"] == 3


def test_snapshot_is_empty_for_unknown_run():
    snap = timing.snapshot("never-seen")
    assert snap.get("stage_ms", {}) == {}
    assert snap.get("stage_count", {}) == {}
    assert "stage_ms_by_paper" not in snap


def test_snapshot_flags_unattributed_timing():
    """A timing with no run bound is a wiring bug, so it is reported, not lost."""
    timing.record("rerank", 1.0)
    snap = timing.snapshot()
    assert snap["timing_unattributed"] is True
    assert snap["stage_ms"]["rerank"] == 1000


def test_stage_context_manager_records_on_exception():
    """Timing must survive a failed block -- a stage that raised is exactly
    when its duration is worth knowing."""
    token = _bind("run-x")
    try:
        with pytest.raises(ValueError, match="boom"), timing.stage("ocr"):
            raise ValueError("boom")
    finally:
        reset_current_run_id(token)
    assert "ocr" in timing.snapshot("run-x")["stage_ms"]


def test_reset_clears_one_run_or_all():
    _bind("run-1")
    timing.record("expand", 1.0)
    timing.reset("run-1")
    assert timing.snapshot("run-1").get("stage_ms", {}) == {}
    timing.record("expand", 1.0)
    timing.reset()
    assert timing.snapshot().get("stage_ms", {}) == {}


# --- token bucket wait ----------------------------------------------------


def test_note_throttle_wait_accumulates_process_total():
    _note_throttle_wait(1.5)
    _note_throttle_wait(2.5)
    assert token_bucket_wait_total() == pytest.approx(4.0)
    assert token_bucket_wait_calls() == 2


def test_wait_attributed_to_bound_run():
    token = _bind("run-wait")
    try:
        _note_throttle_wait(3.0)
    finally:
        reset_current_run_id(token)

    assert token_bucket_wait_for_run("run-wait") == pytest.approx(3.0)
    # Another run must not inherit it.
    assert token_bucket_wait_for_run("other") == 0.0


def test_wait_for_run_falls_back_to_process_total_when_unbound():
    """A caller polling a job with no run bound still gets a real number
    rather than a misleading zero."""
    _note_throttle_wait(7.0)
    assert token_bucket_wait_for_run(None) == pytest.approx(7.0)


def _exhausted_bucket() -> None:
    """Install a Groq bucket with nothing left, so the next call must wait.

    Seeding the bucket directly is deliberate: it exercises the real
    ``_TokenBucket.reserve`` maths rather than a stub, so these tests would
    still catch a regression in the reservation itself.
    """
    bucket = llm_client._TokenBucket(llm_client._TPM_BY_HOST["api.groq.com"])
    bucket.available = 0.0
    _TOKEN_BUCKETS["api.groq.com"] = bucket


def _full_bucket() -> None:
    bucket = llm_client._TokenBucket(llm_client._TPM_BY_HOST["api.groq.com"])
    bucket.available = float(llm_client._TPM_BY_HOST["api.groq.com"])
    _TOKEN_BUCKETS["api.groq.com"] = bucket


@pytest.fixture
def _groq_pacing(monkeypatch):
    """Re-enable Groq token pacing for tests that are specifically about it.

    ``tests/conftest.py`` blanks ``_TPM_BY_HOST`` for every test so the suite
    never waits out a real minute budget. These tests are the exception it
    anticipates: they re-add the host, and replace the sleep so the wait is
    measured without being suffered.
    """
    monkeypatch.setattr(llm_client, "_TPM_BY_HOST", {"api.groq.com": 8_000})
    slept: list[float] = []

    async def _fake_sleep(seconds: float, *args, **kwargs):
        slept.append(seconds)

    monkeypatch.setattr(llm_client.asyncio, "sleep", _fake_sleep)
    return slept


def _groq_client() -> LLMClient:
    return LLMClient(model="test-model", base_url="https://api.groq.com/openai/v1")


async def test_throttle_records_its_sleep(_groq_pacing):
    """The counter must observe the wait that actually happened."""
    reset_token_bucket_stats()
    _exhausted_bucket()

    await _groq_client()._throttle([{"role": "user", "content": "x" * 4000}], 100)

    assert token_bucket_wait_total() > 0
    assert token_bucket_wait_calls() == 1
    # The reported wait and the sleep performed must be the same number, or the
    # UI would report a wait the user did not actually sit through.
    assert token_bucket_wait_total() == pytest.approx(_groq_pacing[0])


async def test_throttle_records_nothing_when_no_wait_needed(_groq_pacing):
    reset_token_bucket_stats()
    _full_bucket()

    await _groq_client()._throttle([{"role": "user", "content": "tiny"}], 1)

    # A zero wait is not a wait: it must not inflate the reported throttle time.
    assert token_bucket_wait_total() == 0.0
    assert token_bucket_wait_calls() == 0
    assert _groq_pacing == []


async def test_throttle_is_a_noop_for_unmetered_hosts(_groq_pacing):
    reset_token_bucket_stats()
    client = LLMClient(model="test-model", base_url="https://example.invalid/openai/v1")
    await client._throttle([{"role": "user", "content": "x" * 10_000}], 8192)
    assert token_bucket_wait_total() == 0.0
    assert _groq_pacing == []


def test_throttle_wait_does_not_set_degraded():
    """The degraded-vs-wait boundary.

    A minute-level token-budget wait is transient: the window resets by itself
    and the run is healthy. If throttling ever set llm_degraded, a working run
    would be reported as a failed one and every downstream stage would fall
    back to its degraded path for no reason.
    """
    llm_client.reset_llm_availability()
    _note_throttle_wait(120.0)
    assert llm_client.is_llm_degraded() is False
    assert token_bucket_wait_total() == pytest.approx(120.0)


async def test_retry_attempts_each_count_their_own_wait(_groq_pacing):
    """Retries re-enter _throttle, so their waits are real wall clock the user
    waited through and must be included, not deduplicated."""
    reset_token_bucket_stats()
    _exhausted_bucket()

    messages = [{"role": "user", "content": "x" * 4000}]
    client = _groq_client()
    await client._throttle(messages, 100)
    first = token_bucket_wait_total()
    await client._throttle(messages, 100)

    assert token_bucket_wait_total() > first
    assert token_bucket_wait_calls() == 2


async def test_wait_is_attributed_to_the_run_that_caused_it(_groq_pacing):
    """The end-to-end path: a throttle inside a bound run must show up on that
    run, and nowhere else."""
    reset_token_bucket_stats()
    _exhausted_bucket()

    token = _bind("run-throttle")
    try:
        await _groq_client()._throttle([{"role": "user", "content": "x" * 4000}], 100)
    finally:
        reset_current_run_id(token)

    assert token_bucket_wait_for_run("run-throttle") > 0
    assert token_bucket_wait_for_run("unrelated-run") == 0.0


class _FakeClock:
    """Stand-in for ``time`` so wait intervals can be placed precisely."""

    def __init__(self, start: float = 1000.0):
        self._now = start

    def monotonic(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


def test_throttled_wall_unions_overlapping_waits(monkeypatch):
    """Overlapping sleeps must count once, unlike the summed counter.

    Extraction runs papers concurrently, so summed wait legitimately exceeds
    wall clock -- which makes the sum unusable as a "how stalled was the run"
    number. This pins the union, which is the one that may be compared against
    the run total.
    """
    clock = _FakeClock()
    monkeypatch.setattr(llm_client, "time", clock)
    reset_token_bucket_stats()

    token = set_current_run_id("run-union")
    try:
        # Task A is blocked from t=0; task B joins at t=30 and both are still
        # blocked at t=60. Elapsed stalled time is 60s, not 90s -- a staggered
        # overlap, so a union that forgets the earliest start cannot pass.
        first = llm_client.begin_throttle_wait()
        clock.advance(30)
        second = llm_client.begin_throttle_wait()
        clock.advance(30)
        llm_client.end_throttle_wait(first)
        llm_client.end_throttle_wait(second)

        union = llm_client.token_bucket_throttled_for_run("run-union")
        process_union = llm_client.token_bucket_throttled_total()

        # The summed counter sees both sleeps in full: 60 + 30 = 90s.
        _note_throttle_wait(60.0)
        _note_throttle_wait(30.0)
        summed = token_bucket_wait_for_run("run-union")
    finally:
        reset_current_run_id(token)

    assert summed == pytest.approx(90.0)
    assert union == pytest.approx(60.0)
    assert process_union == pytest.approx(60.0)
    # The whole point: these must not be interchangeable.
    assert union < summed


def test_throttled_wall_adds_non_overlapping_waits(monkeypatch):
    """Sequential waits add up; only overlap is deduplicated."""
    clock = _FakeClock()
    monkeypatch.setattr(llm_client, "time", clock)
    reset_token_bucket_stats()

    token = set_current_run_id("run-seq")
    try:
        for _ in range(3):
            handle = llm_client.begin_throttle_wait()
            clock.advance(10)
            llm_client.end_throttle_wait(handle)
        union = llm_client.token_bucket_throttled_for_run("run-seq")
    finally:
        reset_current_run_id(token)

    assert union == pytest.approx(30.0)


def test_throttled_wall_for_unknown_run_is_zero_not_process_total():
    """An unknown run reports 0.0, not the process figure.

    The summed accessor falls back to the process total when no run is bound,
    which is right for a caller asking "is this process throttled". Here the
    caller names a specific job, and substituting a process-wide number would
    silently overstate that job's stall time.
    """
    reset_token_bucket_stats()
    # No run bound: only the process key is opened.
    handle = llm_client.begin_throttle_wait()
    llm_client.end_throttle_wait(handle)

    assert llm_client.token_bucket_throttled_for_run("some-other-run") == 0.0
    assert llm_client.token_bucket_throttled_for_run(None) >= 0.0
