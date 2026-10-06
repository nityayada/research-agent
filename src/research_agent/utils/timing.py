"""Per-sub-stage wall-clock timing for a single research run.

Why this exists: the pipeline reports one stage per node (``api._NODE_PROGRESS``),
so a 25-minute cold run looks identical whether it spent its time on arXiv
pacing, the MiniLM load, OCR, or provider throttling. These counters let the
run say where the time actually went, which is what makes latency work
measurable instead of guesswork.

Design notes:

* Timings are keyed by the run id already bound by ``workflows.graph._bound_to_run``,
  so a stage deep in ``pdf_processor`` can record time without any of its
  callers threading a metadata dict through their signatures.
* Cumulative (summed across papers) for stages that run per paper, plus a count,
  because "12 papers x 8s of OCR" and "1 paper x 96s of OCR" need different
  fixes and the same total hides which one happened.
* Wall clock, not CPU. Concurrency is intra-node (``asyncio.gather`` over
  papers), so a cumulative total can exceed the stage's own duration. That is
  intended: it measures provider+CPU cost, which is what we are trying to cut.
* This is instrumentation only. It never changes a pipeline decision, and a
  timing failure must never fail a run -- every recorder swallows its own errors.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

_LOCK = threading.Lock()

_log = logging.getLogger(__name__)

# run_id -> stage key -> cumulative seconds
_MS_BY_RUN: dict[str, dict[str, float]] = {}
# run_id -> stage key -> invocation count
_COUNT_BY_RUN: dict[str, dict[str, int]] = {}
# run_id -> stage key -> paper_id -> seconds (for per-paper stages)
_PER_PAPER: dict[str, dict[str, dict[str, float]]] = {}

# Recorded under this key when no run is bound, so a timing is never silently
# dropped -- an unattributed bucket is visible in the snapshot rather than lost.
UNATTRIBUTED = "__unattributed__"


def _run_id() -> str:
    # Imported lazily so this module stays importable without storage.
    from research_agent.storage.db import current_run_id

    return current_run_id() or UNATTRIBUTED


def record(key: str, seconds: float) -> None:
    """Add ``seconds`` to the cumulative total for ``key`` in the bound run."""
    try:
        run_id = _run_id()
        with _LOCK:
            _MS_BY_RUN.setdefault(run_id, {})
            _MS_BY_RUN[run_id][key] = _MS_BY_RUN[run_id].get(key, 0.0) + seconds
            _COUNT_BY_RUN.setdefault(run_id, {})
            _COUNT_BY_RUN[run_id][key] = _COUNT_BY_RUN[run_id].get(key, 0) + 1
    except Exception as exc:  # noqa: BLE001 - instrumentation must never fail a run
        # Swallowed, but not silently: a lost timing must be traceable, or a
        # stage would simply vanish from the table with no explanation.
        _log.debug("timing.record failed for key=%s", key, exc_info=exc)


def record_paper(key: str, paper_id: str, seconds: float) -> None:
    """Add ``seconds`` to ``key`` for one specific paper.

    Also rolls into the cumulative total so per-paper and aggregate views agree.
    """
    try:
        run_id = _run_id()
        with _LOCK:
            _PER_PAPER.setdefault(run_id, {}).setdefault(key, {})
            per_paper = _PER_PAPER[run_id][key]
            per_paper[paper_id] = round(per_paper.get(paper_id, 0.0) + seconds, 3)
            _MS_BY_RUN.setdefault(run_id, {})
            _MS_BY_RUN[run_id][key] = _MS_BY_RUN[run_id].get(key, 0.0) + seconds
            _COUNT_BY_RUN.setdefault(run_id, {})
            _COUNT_BY_RUN[run_id][key] = _COUNT_BY_RUN[run_id].get(key, 0) + 1
    except Exception as exc:  # noqa: BLE001
        _log.debug(
            "timing.record_paper failed for key=%s paper=%s", key, paper_id, exc_info=exc
        )


@contextmanager
def stage(key: str) -> Iterator[None]:
    """Time a block and record it under ``key``. Never raises on the body."""
    start = time.perf_counter()
    try:
        yield
    finally:
        record(key, time.perf_counter() - start)


@contextmanager
def paper_stage(key: str, paper_id: str) -> Iterator[None]:
    """Time a block for one paper and record it under ``key``/``paper_id``."""
    start = time.perf_counter()
    try:
        yield
    finally:
        record_paper(key, paper_id, time.perf_counter() - start)


def snapshot(run_id: str | None = None) -> dict:
    """Timing block for ``run_id`` (or the bound run), ready for run_metadata.

    Keys are milliseconds because that is what a reader compares against a
    latency budget; seconds are awkward to eyeball in a UI. Values are rounded
    to whole milliseconds -- sub-millisecond precision is noise here.
    """
    try:
        target = run_id or _run_id()
        with _LOCK:
            ms = dict(_MS_BY_RUN.get(target, {}))
            counts = dict(_COUNT_BY_RUN.get(target, {}))
            per_paper = {
                key: dict(values) for key, values in _PER_PAPER.get(target, {}).items()
            }
        out: dict = {
            "stage_ms": {k: round(v * 1000) for k, v in sorted(ms.items())},
            "stage_count": dict(sorted(counts.items())),
        }
        if per_paper:
            out["stage_ms_by_paper"] = {
                key: {pid: round(ms_val * 1000) for pid, ms_val in sorted(values.items())}
                for key, values in sorted(per_paper.items())
            }
        if target == UNATTRIBUTED and ms:
            # A timing with no run attached is a wiring bug, not a measurement.
            out["timing_unattributed"] = True
        return out
    except Exception:  # noqa: BLE001
        return {}


def reset(run_id: str | None = None) -> None:
    """Drop timings for one run, or for everything when ``run_id`` is None."""
    with _LOCK:
        if run_id is None:
            _MS_BY_RUN.clear()
            _COUNT_BY_RUN.clear()
            _PER_PAPER.clear()
            return
        _MS_BY_RUN.pop(run_id, None)
        _COUNT_BY_RUN.pop(run_id, None)
        _PER_PAPER.pop(run_id, None)
