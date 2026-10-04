from __future__ import annotations

import hashlib
import json
import logging

from research_agent.config.settings import settings
from research_agent.llm.router import get_router
from research_agent.models.schemas import PaperMetadata, PaperRole
from research_agent.ranking.relevance import normalize_relevance
from research_agent.storage import db as store

_log = logging.getLogger(__name__)

# The rerank prompt carries every candidate's title + abstract; on budget
# tiers the output token bill is what stalls runs, and only the top candidates
# can realistically win a parse-pool slot anyway. Cap the payload to the top
# combined-score candidates; the rest simply keep their heuristic ordering.
_RERANK_INPUT_CAP = 25

# Bump either when the prompt/schema changes so stale cached classifications
# are never reused (cache key includes both).
_RERANK_PROMPT_VERSION = "1"
_RERANK_SCHEMA_VERSION = "1"

# Cheap-classification stage: keyed on (topic + candidate fingerprint +
# prompt + schema + model/provider) exactly like extraction, so a repeat run
# of the same topic reuses stored verdicts without fresh LLM calls.
_RERANK_TASK = "rerank"

_RERANK_PROMPT = """Given a research topic and a list of candidate papers, classify each paper by relevance and research role.

Topic: "{topic}"

For each paper, output a JSON object with:
- "paper_id": the paper's ID
- "relevance": float from 0.0 to 1.0
- "role": one of foundational, core_method, major_improvement, survey, evaluation, application, recent_direction
- "reason": short explanation of why this paper matters for the topic

If the topic names a concrete architecture, method, or technique, mark the paper
that introduced it as "foundational" (e.g. for "Transformer", the paper titled
"Attention Is All You Need").

Papers:
{papers_json}

Return a JSON array of these objects."""


async def llm_rerank(
    papers: list[PaperMetadata],
    topic: str,
    top_k: int | None = None,
) -> list[PaperMetadata]:
    if not papers:
        return []

    if top_k is None:
        top_k = settings.TOP_K_CANDIDATES

    client = get_router()

    papers_json = [
        {
            "paper_id": p.paper_id,
            "title": p.title,
            "abstract": p.abstract[:500],
        }
        for p in papers[: min(len(papers), _RERANK_INPUT_CAP)]
    ]

    cache_key: str | None = None
    if settings.LLM_CACHE_ENABLED:
        fingerprint = hashlib.sha256(
            json.dumps([(p.paper_id, p.title) for p in papers]).encode("utf-8")
        ).hexdigest()
        cache_key = store.result_cache_key(
            _RERANK_TASK,
            model=settings.LLM_MODEL,
            provider=settings.LLM_PROVIDER or "groq",
            prompt_version=_RERANK_PROMPT_VERSION,
            schema_version=_RERANK_SCHEMA_VERSION,
            extra=f"{topic}\x1f{fingerprint}",
        )
        cached = store.get_cached_result(cache_key)
        if isinstance(cached, list):
            _apply_classification(cached, papers)
            _log.info("rerank: reused stored classification for %d paper(s)", len(cached))
            return _scored(papers, top_k)

    try:
        result, _prov = await client.complete_json(
            messages=[
                {
                    "role": "system",
                    "content": "You are an academic research assistant that ranks papers.",
                },
                {
                    "role": "user",
                    "content": _RERANK_PROMPT.format(
                        topic=topic, papers_json=json.dumps(papers_json, indent=2)
                    ),
                },
            ],
            response_schema={
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "paper_id": {"type": "string"},
                        "relevance": {"type": "number"},
                        "role": {
                            "type": "string",
                            "enum": [
                                "foundational",
                                "core_method",
                                "major_improvement",
                                "survey",
                                "evaluation",
                                "application",
                                "recent_direction",
                            ],
                        },
                        "reason": {"type": "string"},
                    },
                    "required": ["paper_id", "relevance", "role", "reason"],
                },
            },
            max_tokens=settings.LLM_CLASSIFICATION_MAX_TOKENS,
            temperature=0.2,
            stage="rerank",
        )

        items: list = []
        if isinstance(result, list):
            items = result
        elif isinstance(result, dict):
            # Some providers/models wrap the array (e.g. {"papers": [...]}).
            items = next((v for v in result.values() if isinstance(v, list)), [])

        if cache_key is not None:
            store.store_cached_result(
                cache_key,
                task=_RERANK_TASK,
                result=items,
                model=settings.LLM_MODEL,
                provider=settings.LLM_PROVIDER or "groq",
            )
        _apply_classification(items, papers)

    except Exception as exc:  # noqa: BLE001
        _log.warning(
            "LLM rerank failed, falling back to heuristic ranking: %s",
            f"{type(exc).__name__}: {exc}",
        )

    return _scored(papers, top_k)


def _apply_classification(items: list, papers: list[PaperMetadata]) -> None:
    """Overlay stored/fresh role + relevance verdicts onto the paper objects."""
    for item in items:
        if not isinstance(item, dict):
            continue
        paper_id = item.get("paper_id", "")
        for paper in papers:
            if paper.paper_id == paper_id:
                relevance = normalize_relevance(item.get("relevance"))
                if relevance is None and item.get("relevance") is not None:
                    _log.warning(
                        "rerank: unusable relevance %r for %s; treating as unjudged",
                        item.get("relevance"),
                        paper_id or paper.paper_id,
                    )
                # An unusable verdict becomes None ("no judgement"), never 0.0:
                # a real 0.0 participates in the relevance floor, so a malformed
                # value must not be laundered into a score that filters papers.
                paper.llm_relevance = relevance
                try:
                    paper.llm_role = PaperRole(item.get("role", "application"))
                except ValueError:
                    paper.llm_role = PaperRole.APPLICATION
                paper.llm_reason = item.get("reason", "")
                break


def _scored(papers: list[PaperMetadata], top_k: int) -> list[PaperMetadata]:
    scored = sorted(
        papers,
        key=lambda p: p.llm_relevance if p.llm_relevance is not None else 0.0,
        reverse=True,
    )
    return scored[:top_k]
