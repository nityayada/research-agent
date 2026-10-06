"""Print a per-sub-stage wall-clock table for one research run.

Reads the Phase 0 instrumentation out of ``run_metadata`` so the numbers are
the run's own record, not a second measurement taken by this script.

Usage:
    PYTHONPATH=src uv run python -m research_agent.eval.timing_table \
        --topic Transformer --init-db
"""

from __future__ import annotations

import argparse
import asyncio
import json

from research_agent.workflows.graph import run_research

# Presentation order. Stages not listed here are appended alphabetically so a
# newly instrumented stage can never go missing from the table.
STAGE_ORDER = [
    "probe",
    "expand",
    "arxiv_search",
    "arxiv_backoff_wait",
    "citations",
    "embed_load",
    "embed_compute",
    "rerank",
    "pdf_download",
    "pdf_parse",
    "ocr",
    "vision",
    "extract",
    "graph_call",
]


def _fmt(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 90:
        return f"{seconds:.1f}s"
    return f"{seconds / 60:.1f}m"


def render(meta: dict) -> str:
    stage_ms: dict = meta.get("stage_ms") or {}
    counts: dict = meta.get("stage_count") or {}
    by_paper: dict = meta.get("stage_ms_by_paper") or {}

    keys = [k for k in STAGE_ORDER if k in stage_ms]
    keys += sorted(k for k in stage_ms if k not in STAGE_ORDER)

    lines = [
        f"{'stage':<22}{'wall clock':>12}{'calls':>8}  note",
        f"{'-' * 22}{'-' * 12}{'-' * 8}  {'-' * 28}",
    ]
    for key in keys:
        seconds = stage_ms[key] / 1000
        note = ""
        if key in by_paper:
            note = f"per-paper x{len(by_paper[key])}"
        lines.append(f"{key:<22}{_fmt(seconds):>12}{counts.get(key, 1):>8}  {note}")

    wait_s = (meta.get("token_bucket_wait_ms") or 0) / 1000
    throttled_s = (meta.get("token_bucket_throttled_ms") or 0) / 1000
    lines.append(f"{'-' * 22}{'-' * 12}{'-' * 8}  {'-' * 28}")
    lines.append(f"{'WAIT (summed)':<22}{_fmt(wait_s):>12}")
    lines.append(f"{'WAIT (union)':<22}{_fmt(throttled_s):>12}")
    lines.append("  ^ union is the one comparable to wall clock; the sum counts")
    lines.append("    overlapping sleeps repeatedly and can exceed the run total")
    lines.append("")
    lines.append(f"  status={meta.get('pipeline_status')} overall={meta.get('overall')}")
    lines.append(
        f"  corpus={meta.get('corpus_size')} parsed={meta.get('parsed_count')} "
        f"failed={len(meta.get('failed_papers') or [])} "
        f"llm_calls={meta.get('llm_calls')} degraded={meta.get('llm_degraded')}"
    )
    # The two counts that decide how much quota a run burns: every analysis
    # costs an extraction call, and every architecture graph is its own call.
    lines.append(
        f"  graph_calls={counts.get('graph_call', 0)} "
        f"extract_calls={counts.get('extract', 0)} "
        f"graph_wall={_fmt(stage_ms.get('graph_call', 0) / 1000)}"
    )
    if meta.get("timing_unattributed"):
        lines.append("  WARNING: unattributed timings present -- instrumentation wiring bug")
    if meta.get("errors"):
        lines.append(f"  errors: {json.dumps(meta['errors'])[:400]}")
    return "\n".join(lines)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", required=True)
    ap.add_argument("--init-db", action="store_true", help="create tables first")
    args = ap.parse_args()

    # The API creates tables in its lifespan; a standalone runner does not get
    # that, and every store call would fail against an empty file.
    if args.init_db:
        from research_agent.storage.db import init_db

        init_db()

    print(f"running cold topic: {args.topic!r} (this takes tens of minutes)")
    state = await run_research(args.topic)
    meta = state.get("run_metadata") or {}
    print()
    print(f"=== {args.topic} ===")
    print(render(meta))


if __name__ == "__main__":
    asyncio.run(main())
