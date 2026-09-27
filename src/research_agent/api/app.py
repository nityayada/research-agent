from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from research_agent.llm.client import (
    check_llm_health,
    is_llm_degraded,
    last_llm_error,
    reset_llm_availability,
)
from research_agent.llm.router import reset_router
from research_agent.workflows import nodes as workflow_nodes
from research_agent.workflows.graph import build_graph
from research_agent.workflows.state import initial_state

_log = logging.getLogger(__name__)

# Node -> (stage label, progress) so the UI can show where a long run is.
_NODE_PROGRESS: dict[str, tuple[str, float]] = {
    "ensure_run_id": ("starting", 0.05),
    "expand_queries": ("expanding queries", 0.1),
    "discover": ("discovering papers", 0.25),
    "citations": ("scoring citations", 0.32),
    "rank": ("ranking papers", 0.4),
    "parse": ("parsing PDFs", 0.6),
    "extract": ("extracting insights", 0.75),
    "select": ("selecting final papers", 0.78),
    "map": ("mapping themes", 0.85),
    "timeline": ("building timeline", 0.9),
    "reading_path": ("building reading path", 0.95),
    "landscape": ("finalizing", 0.99),
}


class TopicRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=500)


class JobCreated(BaseModel):
    research_id: str
    status: str
    cached: bool = False
    warning: str | None = None


def _normalize_topic(topic: str) -> str:
    """Case/whitespace-folded topic so "Transformer" and "transformer!" reuse
    the same in-memory result (in-process cache, per user choice)."""
    return " ".join(topic.casefold().split()).strip(" " + ".,;:!?\"'()[]{}")


class JobStatus(BaseModel):
    research_id: str
    topic: str
    status: str
    stage: str
    progress: float
    error: str | None = None
    errors: list[str] = Field(default_factory=list)
    run_metadata: dict[str, Any] = Field(default_factory=dict)


def _dump_paper(paper: Any) -> dict:
    if hasattr(paper, "model_dump"):
        return paper.model_dump()
    if isinstance(paper, dict):
        return paper
    return {"title": str(paper)}


def _dump_insight(insight: Any, paper: Any | None) -> dict:
    if hasattr(insight, "model_dump"):
        data = insight.model_dump(mode="json")
    elif isinstance(insight, dict):
        data = dict(insight)
    else:
        data = {"paper_id": str(insight)}
    out = dict(data)
    out["evidence"] = list(data.get("evidence", []))
    if paper is not None:
        out["combined_score"] = getattr(paper, "combined_score", None)
        out["llm_relevance"] = getattr(paper, "llm_relevance", None)
        out["llm_reason"] = getattr(paper, "llm_reason", None)
    return out


def create_app() -> FastAPI:
    jobs: dict[str, dict] = {}
    # In-memory cache: normalized topic -> most recent research_id. Re-submitting
    # the same topic reuses the existing queued/running/completed run instead of
    # burning another ~minutes (and LLM quota) on an identical pipeline.
    topic_index: dict[str, str] = {}
    jobs_lock = threading.Lock()
    # Background research runs do heavy blocking work (torch embeddings, curl
    # subprocesses, MuPDF/OCR parsing). Running them on the FastAPI event loop
    # starves the polling GET /research/{id} endpoints, so the Next proxy
    # times out with 500s. A bounded thread pool keeps the HTTP loop free.
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            # One cheap GET /models at startup catches a retired model id or
            # bad key before a run burns dozens of failed calls discovering it.
            # Non-fatal: the backend must still boot when offline.
            try:
                ok, detail = await check_llm_health()
            except Exception as exc:  # noqa: BLE001
                ok, detail = False, f"health check crashed: {exc}"
            app.state.llm_health = {"ok": ok, "detail": detail}
            if not ok:
                _log.warning("LLM health check failed at startup: %s", detail)
            yield
        finally:
            executor.shutdown(wait=False)

    app = FastAPI(title="Research Agent API", version="0.1.0", lifespan=lifespan)
    app.state.jobs = jobs
    app.state.executor = executor
    app.state.llm_health = {"ok": None, "detail": "not checked yet"}

    def _run_job_thread(research_id: str, topic: str) -> None:
        # Each worker thread runs the graph in its own fresh loop; the heavy
        # blocking work keeps the HTTP event loop responsive.
        asyncio.run(_run_job(research_id, topic))

    async def _run_job(research_id: str, topic: str) -> None:
        job = jobs[research_id]
        job["status"] = "running"
        job["stage"] = "starting"
        job["progress"] = 0.05
        try:
            # A fresh run must not inherit a previous run's quota exhaustion
            # (the circuit breaker is process-wide so it has to be reset).
            reset_llm_availability()
            reset_router()
            # Stream node-by-node (instead of one opaque await) so long
            # runs report live stage/progress instead of stalling at 0.5.
            graph = build_graph()
            merged: dict = dict(initial_state(topic, run_id=research_id))
            # Carry a pre-run degraded warning into the graph's error list so
            # it surfaces in the pipeline-warnings UI even if the run itself
            # recovers (fresh quota became available mid-run).
            pre_warnings = [job["pre_warning"]] if job.get("pre_warning") else []
            if pre_warnings:
                merged["errors"] = [*pre_warnings, *merged.get("errors", [])]
            async for event in graph.astream(merged):
                for node, update in event.items():
                    if isinstance(update, dict):
                        merged.update(update)
                    if node in _NODE_PROGRESS:
                        stage, progress = _NODE_PROGRESS[node]
                        job["stage"] = stage
                        job["progress"] = progress
            final = merged
            with jobs_lock:
                meta = dict(final.get("run_metadata", {}))
                meta["llm_degraded"] = is_llm_degraded()
                # The actual LLM failure reason (if any) so paper pages can
                # name the cause instead of guessing "quota or parse issue".
                meta["llm_error"] = last_llm_error()
                job["result"] = final
                job["errors"] = list(final.get("errors", []))
                job["run_metadata"] = meta
                job["status"] = "completed"
                job["stage"] = "completed"
                job["progress"] = 1.0
        except Exception as exc:  # noqa: BLE001
            with jobs_lock:
                job["status"] = "failed"
                job["stage"] = "failed"
                job["error"] = str(exc)

    @app.post("/research", response_model=JobCreated, status_code=202)
    async def submit_research(req: TopicRequest) -> JobCreated:
        key = _normalize_topic(req.topic)
        with jobs_lock:
            existing_id = topic_index.get(key)
            if existing_id and existing_id in jobs:
                existing = jobs[existing_id]
                if existing["status"] in ("queued", "running", "completed"):
                    # Reuse the existing run for this topic (in-memory cache).
                    warning = existing.get("pre_warning")
                    return JobCreated(
                        research_id=existing_id,
                        status=existing["status"],
                        cached=True,
                        warning=warning,
                    )
        # Pre-run degraded check: warn up front (without blocking — a degraded
        # run still completes with metadata-only summaries) rather than have the
        # user wonder why every paper page is near-empty.
        pre_warning: str | None = None
        health = getattr(app.state, "llm_health", None) or {}
        if is_llm_degraded():
            pre_warning = (
                "LLM quota is currently exhausted. This run will still proceed, "
                "but papers may show metadata-only summaries until the quota "
                "resets (full-text analysis needs the LLM)."
            )
        elif health.get("ok") is False:
            # Startup preflight already proved the model/key is unusable —
            # say so now instead of after a full wasted run.
            pre_warning = f"LLM looks unavailable: {health.get('detail')}"
        research_id = str(uuid.uuid4())
        with jobs_lock:
            jobs[research_id] = {
                "research_id": research_id,
                "topic": req.topic,
                "status": "queued",
                "stage": "queued",
                "progress": 0.0,
                "error": None,
                "errors": [],
                "pre_warning": pre_warning,
                "run_metadata": {"llm_degraded": pre_warning is not None},
                "result": None,
            }
            topic_index[key] = research_id
        executor.submit(_run_job_thread, research_id, req.topic)
        return JobCreated(research_id=research_id, status="queued", warning=pre_warning)

    def _get_job(research_id: str) -> dict:
        job = jobs.get(research_id)
        if job is None:
            raise HTTPException(status_code=404, detail="research job not found")
        return job

    @app.get("/research/{research_id}", response_model=JobStatus)
    async def get_status(research_id: str) -> JobStatus:
        job = _get_job(research_id)
        return JobStatus(
            research_id=job["research_id"],
            topic=job["topic"],
            status=job["status"],
            stage=job["stage"],
            progress=job["progress"],
            error=job["error"],
            errors=list(job.get("errors", [])),
            run_metadata=dict(job.get("run_metadata", {})),
        )

    @app.get("/research/{research_id}/landscape")
    async def get_landscape(research_id: str) -> dict:
        job = _get_job(research_id)
        if job["status"] != "completed" or not job["result"]:
            raise HTTPException(
                status_code=409, detail=f"job not completed (status={job['status']})"
            )
        return job["result"].get("research_landscape", {})

    @app.get("/research/{research_id}/papers")
    async def get_papers(research_id: str) -> dict:
        job = _get_job(research_id)
        if job["status"] != "completed" or not job["result"]:
            raise HTTPException(
                status_code=409, detail=f"job not completed (status={job['status']})"
            )
        papers = job["result"].get("selected_papers", [])
        return {"papers": [_dump_paper(p) for p in papers]}

    @app.get("/health")
    async def health() -> dict:
        """Liveness + cached LLM preflight result (checked once at startup).
        Lets the UI/operator see a retired model or bad key without running
        a full pipeline first."""
        cached = getattr(app.state, "llm_health", None) or {}
        return {
            "status": "ok",
            "llm_degraded": is_llm_degraded(),
            "llm_error": last_llm_error(),
            "llm_health": cached,
        }

    @app.get("/research/{research_id}/insights")
    async def get_insights(research_id: str) -> dict:
        job = _get_job(research_id)
        if job["status"] != "completed" or not job["result"]:
            raise HTTPException(
                status_code=409, detail=f"job not completed (status={job['status']})"
            )
        insights = job["result"].get("paper_insights", [])
        papers_by_id = {p.paper_id: p for p in job["result"].get("selected_papers", [])}
        return {"insights": [_dump_insight(i, papers_by_id.get(i.paper_id)) for i in insights]}

    def _retry_set(result: dict) -> tuple[list, list]:
        """Papers whose analysis can be retried from stored documents vs
        papers with no stored document (parse failed: retry needs a
        re-download, which this endpoint does not do)."""
        insights = {i.paper_id: i for i in result.get("paper_insights", [])}
        docs = {d.get("paper_id", ""): d for d in result.get("documents", [])}
        retryable: list = []
        needs_parse: list = []
        for paper in result.get("selected_papers", []):
            insight = insights.get(paper.paper_id)
            if insight is not None and workflow_nodes._complete_fulltext(insight):
                continue
            if paper.paper_id in docs:
                retryable.append(paper)
            else:
                needs_parse.append(paper.paper_id)
        return retryable, needs_parse

    async def _rerun_analysis_stages(research_id: str) -> None:
        """Background analysis-only retry: stored documents -> extract ->
        select -> map -> timeline -> reading path -> landscape. Never
        re-downloads: papers without a stored document are reported, not
        retried."""
        job = jobs[research_id]
        try:
            reset_llm_availability()
            reset_router()
            merged: dict = dict(job["result"])
            retryable, needs_parse = _retry_set(merged)
            docs = {d.get("paper_id", ""): d for d in merged.get("documents", [])}
            sub = {
                **merged,
                "selected_papers": retryable,
                "documents": [docs[p.paper_id] for p in retryable],
                "errors": [],
                "run_metadata": dict(merged.get("run_metadata", {})),
            }
            if retryable:
                update = await workflow_nodes.extract_node(sub)
                fresh = {i.paper_id: i for i in update.get("paper_insights", [])}
                kept = {
                    i.paper_id: i
                    for i in merged.get("paper_insights", [])
                    if i.paper_id not in fresh
                }
                kept.update(fresh)
                merged["paper_insights"] = [
                    kept[p.paper_id]
                    for p in merged.get("selected_papers", [])
                    if p.paper_id in kept
                ]
                merged["errors"] = [
                    *merged.get("errors", []),
                    *update.get("errors", []),
                ]
                merged["run_metadata"] = update.get("run_metadata", merged["run_metadata"])
            if needs_parse:
                merged["errors"] = [
                    *merged.get("errors", []),
                    (
                        f"retry: {len(needs_parse)} paper(s) have no stored document "
                        f"({', '.join(needs_parse[:8])}); re-run the topic to re-parse them"
                    ),
                ]
            for step in (
                workflow_nodes.select_node,
                workflow_nodes.map_node,
                workflow_nodes.timeline_node,
                workflow_nodes.reading_path_node,
                workflow_nodes.landscape_node,
            ):
                update = await step(merged)
                if isinstance(update, dict):
                    merged.update(update)
            with jobs_lock:
                meta = dict(merged.get("run_metadata", {}))
                meta["llm_degraded"] = is_llm_degraded()
                meta["llm_error"] = last_llm_error()
                job["result"] = merged
                job["errors"] = list(merged.get("errors", []))
                job["run_metadata"] = meta
                job["status"] = "completed"
                job["stage"] = "completed"
                job["progress"] = 1.0
        except Exception as exc:  # noqa: BLE001
            with jobs_lock:
                job["status"] = "failed"
                job["stage"] = "failed"
                job["error"] = str(exc)

    def _retry_job_thread(research_id: str) -> None:
        asyncio.run(_rerun_analysis_stages(research_id))

    @app.post("/research/{research_id}/retry-analysis", status_code=202)
    async def retry_analysis(research_id: str) -> dict:
        """Re-analyze failed papers from STORED extracted text (no PDF
        re-download). Runs in the background; poll GET /research/{id}."""
        job = _get_job(research_id)
        if job["status"] != "completed" or not job["result"]:
            raise HTTPException(
                status_code=409, detail=f"job not completed (status={job['status']})"
            )
        retryable, needs_parse = _retry_set(job["result"])
        if not retryable:
            return {
                "research_id": research_id,
                "status": job["status"],
                "retried": [],
                "needs_parse": needs_parse,
                "detail": "nothing to retry: all papers already have complete analyses",
            }
        with jobs_lock:
            job["status"] = "running"
            job["stage"] = "retrying analysis"
            job["progress"] = 0.5
            job["error"] = None
        executor.submit(_retry_job_thread, research_id)
        return {
            "research_id": research_id,
            "status": "running",
            "retried": [p.paper_id for p in retryable],
            "needs_parse": needs_parse,
        }

    return app


app = create_app()
