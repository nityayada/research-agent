from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from research_agent.chat import create_chat_service
from research_agent.config.settings import settings
from research_agent.discovery.exact_match import (
    ExactMatchProbe,
    probe_exact_paper_match,
)
from research_agent.extraction.paper_extractor import vision_only_nodes
from research_agent.llm.client import (
    check_llm_health,
    is_llm_degraded,
    last_llm_error,
    reset_llm_availability,
    token_bucket_throttled_for_run,
    token_bucket_throttled_total,
    token_bucket_wait_calls,
    token_bucket_wait_for_run,
)
from research_agent.llm.router import reset_router
from research_agent.models.schemas import ChatRequest, ChatResponse
from research_agent.storage import db as store
from research_agent.utils import timing
from research_agent.workflows import nodes as workflow_nodes
from research_agent.workflows.graph import build_graph
from research_agent.workflows.state import initial_state

_log = logging.getLogger(__name__)


def _merge_probe_timing(meta: dict, probe_ms: float | None) -> None:
    """Add the exact-match probe's wall clock to ``meta['stage_ms']``.

    The probe runs before the run id is minted, so it never reaches the
    run-scoped timing collector; it is measured here and merged afterwards.
    Additive rather than overwriting, so a probe that is somehow recorded twice
    still cannot erase a real measurement.
    """
    if probe_ms is None:
        return
    stage_ms = dict(meta.get("stage_ms") or {})
    stage_ms["probe"] = round(stage_ms.get("probe", 0) + probe_ms)
    meta["stage_ms"] = stage_ms
    stage_count = dict(meta.get("stage_count") or {})
    stage_count["probe"] = stage_count.get("probe", 0) + 1
    meta["stage_count"] = stage_count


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
    mode: Literal["auto", "paper", "field"] = Field(
        default="auto",
        description=(
            "auto analyzes the single paper when the query is exactly one paper's "
            "title and builds a field landscape otherwise; paper forces "
            "single-paper mode; field forces the multi-paper landscape"
        ),
    )
    profile: Literal["quick", "standard"] | None = Field(
        default=None,
        description=(
            "Corpus profile: quick = 5 final / 7 parse (the Phase-3 default, "
            "and the one that fits a free-tier provider minute); standard = "
            "8 / 12. Overrides the CORPUS_PROFILE env default for this run."
        ),
    )


class JobCreated(BaseModel):
    research_id: str
    status: str
    cached: bool = False
    warning: str | None = None
    run_mode: str | None = None
    profile: str | None = None
    exact_match: dict[str, Any] | None = None


def _exact_match_payload(paper: Any) -> dict[str, Any]:
    """Minimal identity of the paper an exact-title query resolved to."""
    return {
        "paper_id": getattr(paper, "paper_id", None),
        "title": getattr(paper, "title", None),
        "pdf_url": getattr(paper, "pdf_url", None),
        "published": str(getattr(paper, "published", "") or ""),
    }


# The landscape contract the frontend relies on: every collection field is a
# list. A run that found nothing (or whose landscape stage errored) must still
# return this shape — returning `{}` crashed the page on `key_papers.length`.
_EMPTY_LANDSCAPE: dict[str, Any] = {
    "topic": "",
    "overview": "",
    "topic_overview": None,
    "key_papers": [],
    "themes": [],
    "evolution": "",
    "timeline": [],
    "relationships": [],
    "reading_path": [],
    "current_directions": [],
    "sources": [],
}


def _shaped_landscape(landscape: Any) -> dict[str, Any]:
    """Coerce a possibly-missing/partial landscape into the full shape."""
    if not isinstance(landscape, dict):
        landscape = {}
    out = dict(_EMPTY_LANDSCAPE)
    out.update(landscape)
    for field in (
        "key_papers",
        "themes",
        "timeline",
        "relationships",
        "reading_path",
        "current_directions",
        "sources",
    ):
        if not isinstance(out.get(field), list):
            out[field] = []
    return out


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
    run_mode: str | None = None
    profile: str | None = None
    exact_match: dict[str, Any] | None = None
    # Seconds this run has spent blocked on the provider's token budget.
    # Reported separately from run_metadata.llm_degraded on purpose: throttling
    # is transient and the run is healthy, so folding it into the degraded flag
    # would misreport a working run as a failed one. See the degraded-vs-wait
    # distinction in llm/client.py.
    llm_wait_s: float = 0.0


def _dump_paper(paper: Any) -> dict:
    if hasattr(paper, "model_dump"):
        return paper.model_dump()
    if isinstance(paper, dict):
        return paper
    return {"title": str(paper)}


def _dump_figure(figure: Any) -> dict:
    """Figure metadata for the evidence panel.

    OCR text is included so a reader can check a figure-sourced component
    against the exact text it was matched in. `image_path` is not exposed: no
    figure image is ever stored or served, and returning a path to nothing
    would be worse than returning nothing.
    """
    if not isinstance(figure, dict):
        return {}
    return {
        "figure_key": figure.get("figure_key"),
        "figure_number": figure.get("figure_number"),
        "page": figure.get("page"),
        "caption": figure.get("caption") or "",
        "source_kind": figure.get("source_kind"),
        "ocr_text": figure.get("ocr_text") or "",
        "ocr_status": figure.get("ocr_status"),
        # An OCR failure is reported rather than hidden: a figure whose labels
        # are missing looks identical to a paper that has no figure.
        "ocr_error": figure.get("ocr_error"),
        "has_ocr": bool(figure.get("ocr_text")),
        # Vision is the third, paid source, read only where the two above were
        # too thin. Reported the same way so "never read" is distinguishable
        # from "read and found nothing".
        "vision_text": figure.get("vision_text") or "",
        "vision_status": figure.get("vision_status"),
        "vision_model": figure.get("vision_model"),
        "has_vision": bool(figure.get("vision_text")),
    }


def _dump_insight(insight: Any, paper: Any | None) -> dict:
    if hasattr(insight, "model_dump"):
        data = insight.model_dump(mode="json")
    elif isinstance(insight, dict):
        data = dict(insight)
    else:
        data = {"paper_id": str(insight)}
    out = dict(data)
    out["evidence"] = list(data.get("evidence", []))
    # Nodes whose label was confirmed only by a vision read are verified against
    # the model output that produced the label, so the status cannot distinguish a
    # correct diagram read from a hallucinated one. Naming them lets the UI mark
    # exactly the claims that want a human glance, without the frontend having to
    # re-derive the rule. Each node also carries its own verified_via.
    vision_only = vision_only_nodes(getattr(insight, "architecture_graph", None))
    out["vision_only_nodes"] = sorted(node.name for node in vision_only)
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
            # Create the SQLite tables once at boot; analysis/LLM-call
            # observability (save_analysis, log_llm_call) is a silent no-op
            # without them, so this runs even when the LLM health check is off.
            try:
                store.init_db()
            except Exception as exc:  # noqa: BLE001
                _log.warning("init_db failed at startup: %s", exc)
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
    # Topic-scoped chat over completed runs. Own provider chain, own token
    # bucket, own failure handling — it can never set llm_degraded or touch the
    # Groq pipeline bucket (see research_agent/chat/).
    chat_service = create_chat_service()

    def _run_job_thread(
        research_id: str,
        topic: str,
        run_mode: str,
        exact_match: Any | None,
        profile: str,
    ) -> None:
        # Each worker thread runs the graph in its own fresh loop; the heavy
        # blocking work keeps the HTTP event loop responsive.
        asyncio.run(_run_job(research_id, topic, run_mode, exact_match, profile))

    async def _run_job(
        research_id: str,
        topic: str,
        run_mode: str,
        exact_match: Any | None,
        profile: str,
    ) -> None:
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
            merged: dict = dict(
                initial_state(
                    topic,
                    run_id=research_id,
                    run_mode=run_mode,
                    profile=profile,
                )
            )
            if exact_match is not None:
                # Seed the single matched paper as the only candidate. The
                # graph's discover/rank stages pass it through untouched, so no
                # second arXiv round-trip and no look-alike titles.
                matched = exact_match.model_copy(deep=True)
                matched.is_canonical = True
                merged["exact_match_paper_id"] = matched.paper_id
                merged["candidate_papers"] = [matched]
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
                _merge_probe_timing(meta, job.get("probe_ms"))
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
                # A failed run is exactly when someone needs the timings: keep
                # whatever the stages managed to record before the failure.
                meta = dict(job.get("run_metadata", {}))
                # Pass the run id explicitly. This handler runs outside the
                # graph's ``_bound_to_run``, so no run is bound here and the
                # ambient lookup would read the UNATTRIBUTED bucket -- losing
                # every timing the stages recorded under their real run id.
                meta.update(timing.snapshot(research_id))
                meta["token_bucket_wait_ms"] = round(
                    token_bucket_wait_for_run(research_id) * 1000
                )
                meta["token_bucket_throttled_ms"] = round(
                    token_bucket_throttled_for_run(research_id) * 1000
                )
                _merge_probe_timing(meta, job.get("probe_ms"))
                job["run_metadata"] = meta
            # The graph's record_run node never ran, so the run left no trace:
            # the job dict is in-memory and dies with this process. Recording the
            # failure here is the only evidence the run happened at all, and a run
            # that cannot be looked up is indistinguishable from one never started.
            store.record_failed_run(research_id, topic, str(exc), run_mode=run_mode)

    @app.post("/research", response_model=JobCreated, status_code=202)
    async def submit_research(req: TopicRequest) -> JobCreated:
        # "Attention Is All You Need" is a paper title, not a field: running a
        # landscape for it returns papers with similar titles and a synthesized
        # overview of a field the user never asked about. Resolve the mode here,
        # before the job starts, so the response can tell the user which one ran
        # and the graph can skip the field-only stages.
        exact_match: Any | None = None
        probe_problem: str | None = None
        probe_ms: float | None = None
        if req.mode in ("auto", "paper"):
            probe_started = time.perf_counter()
            try:
                probe = await probe_exact_paper_match(req.topic)
            except Exception as exc:  # noqa: BLE001
                _log.info("exact-match lookup failed for %r: %s", req.topic, exc)
                probe = ExactMatchProbe(None, failed=True)
            probe_ms = (time.perf_counter() - probe_started) * 1000
            exact_match = probe.match
            if probe.timed_out:
                probe_problem = (
                    "arXiv did not answer the title lookup in time, so this runs "
                    "as a field landscape. Paper discovery may also be slow."
                )
            elif probe.rate_limited:
                probe_problem = (
                    "arXiv is rate limiting this network, so this may return "
                    "fewer papers than usual. Wait a minute and retry for a "
                    "fuller landscape."
                )
        run_mode = "paper" if exact_match is not None else "field"
        profile = req.profile or settings.CORPUS_PROFILE
        # The profile changes the corpus size, so a quick and a standard run of
        # the same topic are different jobs (and different quotas burned).
        key = f"{profile}:{run_mode}:{_normalize_topic(req.topic)}"
        with jobs_lock:
            existing_id = topic_index.get(key)
            if existing_id and existing_id in jobs:
                existing = jobs[existing_id]
                if existing["status"] in ("queued", "running", "completed"):
                    # Reuse the existing run for this topic+mode (in-memory cache).
                    warning = existing.get("pre_warning")
                    return JobCreated(
                        research_id=existing_id,
                        status=existing["status"],
                        cached=True,
                        warning=warning,
                        run_mode=existing.get("run_mode"),
                        profile=existing.get("profile"),
                        exact_match=existing.get("exact_match"),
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
        # A discovery-side problem outranks an LLM note: it is the one that
        # decides how many papers come back at all.
        if probe_problem:
            pre_warning = probe_problem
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
                # The probe runs before the run id exists, so its wall clock
                # cannot ride the run-scoped timing collector. Carried on the job
                # and folded into run_metadata.stage_ms by _run_job instead.
                "probe_ms": probe_ms,
                "run_mode": run_mode,
                "profile": profile,
                "exact_match": _exact_match_payload(exact_match)
                if exact_match is not None
                else None,
                "run_metadata": {
                    "llm_degraded": pre_warning is not None,
                    "mode": run_mode,
                    "profile": profile,
                },
                "result": None,
            }
            topic_index[key] = research_id
        executor.submit(_run_job_thread, research_id, req.topic, run_mode, exact_match, profile)
        return JobCreated(
            research_id=research_id,
            status="queued",
            warning=pre_warning,
            run_mode=run_mode,
            profile=profile,
            exact_match=_exact_match_payload(exact_match) if exact_match is not None else None,
        )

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
            run_mode=job.get("run_mode"),
            profile=job.get("profile"),
            exact_match=job.get("exact_match"),
            # Union (wall-clock-shaped) wait for this run: with intra-node
            # concurrency the summed figure exceeds the run's own duration and
            # reads as degradation. 0.0 for an unknown job, never the process
            # total — a caller polling a specific job wants that job's number.
            llm_wait_s=round(token_bucket_throttled_for_run(job["research_id"]), 1),
        )

    @app.get("/research/{research_id}/landscape")
    async def get_landscape(research_id: str) -> dict:
        job = _get_job(research_id)
        if job["status"] != "completed" or not job["result"]:
            raise HTTPException(
                status_code=409, detail=f"job not completed (status={job['status']})"
            )
        return _shaped_landscape(job["result"].get("research_landscape"))

    @app.get("/research/{research_id}/papers")
    async def get_papers(research_id: str) -> dict:
        job = _get_job(research_id)
        if job["status"] != "completed" or not job["result"]:
            raise HTTPException(
                status_code=409, detail=f"job not completed (status={job['status']})"
            )
        papers = job["result"].get("selected_papers", [])
        return {"papers": [_dump_paper(p) for p in papers]}

    @app.get("/research/{research_id}/papers/{paper_id}/figures")
    async def get_figures(research_id: str, paper_id: str) -> dict:
        """Stored figure metadata for one paper — captions, page numbers, and
        the OCR text a figure-sourced component was read from.

        Text only, deliberately. Figure pixels are never stored or served: a
        rasterised architecture diagram can be re-derived from the PDF, while
        the OCR text is the part that is genuinely unrecoverable and is what the
        evidence panel needs in order to show what a claim was matched against.
        """
        try:
            with store.session_scope() as session:
                figures = store.load_figures(session, paper_id)
        except Exception as exc:  # noqa: BLE001
            _log.warning("figures lookup failed for %s: %s", paper_id, exc)
            figures = []
        return {"paper_id": paper_id, "figures": [_dump_figure(f) for f in figures]}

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
            # Throttle visibility. Kept apart from llm_degraded because a
            # minute-level token-budget wait is transient: the window resets on
            # its own and the run is healthy. These say "slow", not "broken".
            # llm_wait_s is the *union* of wait intervals (wall-clock-shaped);
            # the summed total stays in run_metadata for budget accounting.
            "llm_wait_s": round(token_bucket_throttled_total(), 1),
            "llm_wait_calls": token_bucket_wait_calls(),
        }

    @app.get("/llm-calls")
    async def get_llm_calls(limit: int = 100) -> dict:
        """Most-recent LLM call log (provider, model, input/output sizes,
        latency, error category, retries) — the per-request observability
        record for normal AND degraded runs, newest first."""
        return {"calls": store.list_llm_calls(limit)}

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

    @app.post("/research/{research_id}/chat", response_model=ChatResponse)
    async def research_chat(research_id: str, req: ChatRequest) -> ChatResponse:
        """Topic-scoped question answering over a completed run's selected
        papers. Off the pipeline graph: uses its own provider chain, bucket,
        and failure handling, and never sets llm_degraded."""
        job = _get_job(research_id)
        if job["status"] != "completed" or not job["result"]:
            raise HTTPException(
                status_code=409, detail=f"job not completed (status={job['status']})"
            )
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="question must not be blank")
        if len(question) > settings.CHAT_MAX_QUESTION_CHARS:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"question too long "
                    f"(max {settings.CHAT_MAX_QUESTION_CHARS} characters)"
                ),
            )
        result = job["result"]
        response = await chat_service.chat(
            research_id,
            question,
            list(req.history or []),
            papers=list(result.get("selected_papers", [])),
            insights=list(result.get("paper_insights", [])),
        )
        if (
            response.state.value == "unavailable"
            and response.reason == "rate_limited"
        ):
            # The rate-limited body IS a ChatResponse (state/reason/answer), not
            # a {"detail": ...} envelope, so the client has one shape to read.
            return JSONResponse(status_code=429, content=response.model_dump())
        return response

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
