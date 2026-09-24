from __future__ import annotations

import asyncio
import uuid

from research_agent.discovery.arxiv_client import search_many
from research_agent.discovery.dedup import deduplicate
from research_agent.discovery.query_expansion import expand_queries
from research_agent.extraction.paper_extractor import extract_insights, validate_insights
from research_agent.extraction.pdf_processor import process_paper
from research_agent.mapping.landscape import generate_landscape
from research_agent.mapping.reading_path import generate_reading_path
from research_agent.mapping.theme_relationship import detect_relationships, detect_themes
from research_agent.mapping.timeline import build_timeline
from research_agent.models.schemas import PaperMetadata
from research_agent.ranking.pipeline import rank_papers
from research_agent.workflows.state import ResearchWorkflowState

# Matches the Phase 1 decision: 25 arXiv results per expanded query.
_DISCOVERY_MAX_RESULTS = 25


def _errors(state: ResearchWorkflowState) -> list[str]:
    return list(state.get("errors", []))


async def expand_queries_node(state: ResearchWorkflowState) -> dict:
    topic = state.get("topic", "")
    try:
        expanded = await expand_queries(topic)
        return {"expanded_queries": expanded}
    except Exception as exc:  # noqa: BLE001
        return {
            "expanded_queries": [topic],
            "errors": [*_errors(state), f"expand_queries: {exc}"],
        }


async def discover_node(state: ResearchWorkflowState) -> dict:
    queries = state.get("expanded_queries", []) or [state.get("topic", "")]
    try:
        results = await search_many(queries, max_results_per_query=_DISCOVERY_MAX_RESULTS)
        unique, removed = deduplicate(results["papers"])
        meta = dict(state.get("run_metadata", {}))
        meta.update(
            {
                "raw_count": results["raw_count"],
                "removed_count": removed,
                "candidate_count": len(unique),
            }
        )
        errors = [*_errors(state), *results.get("errors", [])]
        return {
            "candidate_papers": unique,
            "run_metadata": meta,
            "errors": errors,
        }
    except Exception as exc:  # noqa: BLE001
        return {"candidate_papers": [], "errors": [*_errors(state), f"discover: {exc}"]}


async def rank_node(state: ResearchWorkflowState) -> dict:
    candidates = state.get("candidate_papers", [])
    topic = state.get("topic", "")
    try:
        selected = await rank_papers(candidates, topic)
        meta = dict(state.get("run_metadata", {}))
        meta.update({"ranked_count": len(selected), "selected_count": len(selected)})
        return {
            "ranked_papers": selected,
            "selected_papers": selected,
            "run_metadata": meta,
        }
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*_errors(state), f"rank: {exc}"]}


async def parse_node(state: ResearchWorkflowState) -> dict:
    papers = state.get("selected_papers", [])
    documents: list[dict] = []
    errors = _errors(state)
    failed: list[str] = []
    for paper in papers:
        try:
            parsed = process_paper(paper)
            documents.append(
                {
                    "paper_id": paper.paper_id,
                    "title": paper.title,
                    "text": parsed.get("text", ""),
                    "sections": parsed.get("sections", []),
                    "page_count": parsed.get("page_count", 0),
                    "ocr_used": parsed.get("ocr_used", False),
                }
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"parse {paper.paper_id}: {exc}")
            failed.append(paper.paper_id)
    meta = dict(state.get("run_metadata", {}))
    meta.update({"parsed_count": len(documents), "failed_papers": failed})
    return {"documents": documents, "errors": errors, "run_metadata": meta}


async def _extract_one(paper: PaperMetadata, doc: dict) -> tuple[object | None, list[str]]:
    """Extract a single paper's insights; never raises (errors are returned)."""
    problems: list[str] = []
    try:
        insight = await extract_insights(
            paper,
            doc.get("text", ""),
            doc.get("sections", []),
        )
        for problem in validate_insights(insight):
            problems.append(f"validate {paper.paper_id}: {problem}")
        return insight, problems
    except Exception as exc:  # noqa: BLE001
        return None, [f"extract {paper.paper_id}: {exc}"]


async def extract_node(state: ResearchWorkflowState) -> dict:
    papers = {p.paper_id: p for p in state.get("selected_papers", [])}
    documents = state.get("documents", [])
    errors = _errors(state)
    pairs = [
        (papers[doc["paper_id"]], doc) for doc in documents if doc.get("paper_id", "") in papers
    ]
    # Concurrent LLM calls (bounded): 15 serial extractions previously meant
    # one slow response stalled the whole stage; gather keeps it to ~the
    # slowest single call. Semaphore avoids hammering the provider.
    semaphore = asyncio.Semaphore(5)

    async def _bounded(
        paper: PaperMetadata,
        doc: dict,
    ) -> tuple[object | None, list[str]]:
        async with semaphore:
            return await _extract_one(paper, doc)

    insights: list = []
    for insight, problems in await asyncio.gather(*[_bounded(paper, doc) for paper, doc in pairs]):
        errors.extend(problems)
        if insight is not None:
            insights.append(insight)
    return {"paper_insights": insights, "errors": errors}


async def map_node(state: ResearchWorkflowState) -> dict:
    insights = state.get("paper_insights", [])
    try:
        themes, relationships = await asyncio.gather(
            detect_themes(insights),
            detect_relationships(insights),
        )
        return {"themes": themes, "relationships": relationships}
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*_errors(state), f"map: {exc}"]}


async def timeline_node(state: ResearchWorkflowState) -> dict:
    try:
        return {"timeline": build_timeline(state.get("paper_insights", []))}
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*_errors(state), f"timeline: {exc}"]}


async def reading_path_node(state: ResearchWorkflowState) -> dict:
    try:
        return {"reading_path": generate_reading_path(state.get("paper_insights", []))}
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*_errors(state), f"reading_path: {exc}"]}


async def landscape_node(state: ResearchWorkflowState) -> dict:
    try:
        landscape = generate_landscape(
            state.get("topic", ""),
            state.get("paper_insights", []),
            state.get("themes", []),
            state.get("relationships", []),
            state.get("timeline", []),
            state.get("reading_path", []),
        )
        meta = dict(state.get("run_metadata", {}))
        meta.update({"status": "completed"})
        return {"research_landscape": landscape, "run_metadata": meta}
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*_errors(state), f"landscape: {exc}"]}


def ensure_run_id(state: ResearchWorkflowState) -> dict:
    if state.get("run_id"):
        return {}
    return {"run_id": str(uuid.uuid4())}
