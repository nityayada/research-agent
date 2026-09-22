from __future__ import annotations

import asyncio
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from research_agent.workflows.graph import run_research


class TopicRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=500)


class JobCreated(BaseModel):
    research_id: str
    status: str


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


def create_app() -> FastAPI:
    app = FastAPI(title="Research Agent API", version="0.1.0")
    jobs: dict[str, dict] = {}
    app.state.jobs = jobs

    async def _run_job(research_id: str, topic: str) -> None:
        job = jobs[research_id]
        job["status"] = "running"
        job["stage"] = "running"
        job["progress"] = 0.5
        try:
            final = await run_research(topic, run_id=research_id)
            job["result"] = final
            job["errors"] = list(final.get("errors", []))
            job["run_metadata"] = dict(final.get("run_metadata", {}))
            job["status"] = "completed"
            job["stage"] = "completed"
            job["progress"] = 1.0
        except Exception as exc:  # noqa: BLE001
            job["status"] = "failed"
            job["stage"] = "failed"
            job["error"] = str(exc)

    @app.post("/research", response_model=JobCreated, status_code=202)
    async def submit_research(req: TopicRequest) -> JobCreated:
        research_id = str(uuid.uuid4())
        jobs[research_id] = {
            "research_id": research_id,
            "topic": req.topic,
            "status": "queued",
            "stage": "queued",
            "progress": 0.0,
            "error": None,
            "errors": [],
            "run_metadata": {},
            "result": None,
        }
        asyncio.get_running_loop().create_task(_run_job(research_id, req.topic))
        return JobCreated(research_id=research_id, status="queued")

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

    return app


app = create_app()
