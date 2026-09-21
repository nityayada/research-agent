from __future__ import annotations

from research_agent.config.settings import settings
from research_agent.llm.client import LLMClient
from research_agent.models.schemas import PaperMetadata, PaperRole

_RERANK_PROMPT = """Given a research topic and a list of candidate papers, classify each paper by relevance and research role.

Topic: "{topic}"

For each paper, output a JSON object with:
- "paper_id": the paper's ID
- "relevance": float from 0.0 to 1.0
- "role": one of foundational, core_method, major_improvement, survey, evaluation, application, recent_direction
- "reason": short explanation of why this paper matters for the topic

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

    client = LLMClient()

    papers_json = [
        {
            "paper_id": p.paper_id,
            "title": p.title,
            "abstract": p.abstract[:500],
        }
        for p in papers[: top_k * 2]
    ]

    try:
        result = await client.complete_json(
            messages=[
                {
                    "role": "system",
                    "content": "You are an academic research assistant that ranks papers.",
                },
                {
                    "role": "user",
                    "content": _RERANK_PROMPT.format(
                        topic=topic, papers_json=__import__("json").dumps(papers_json, indent=2)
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
            max_tokens=4096,
            temperature=0.2,
            retries=3,
        )

        for item in result:
            paper_id = item.get("paper_id", "")
            for paper in papers:
                if paper.paper_id == paper_id:
                    paper.llm_relevance = item.get("relevance")
                    try:
                        paper.llm_role = PaperRole(item.get("role", "application"))
                    except ValueError:
                        paper.llm_role = PaperRole.APPLICATION
                    paper.llm_reason = item.get("reason", "")
                    break

    except Exception:  # noqa: BLE001, S110
        pass

    scored = sorted(
        papers,
        key=lambda p: p.llm_relevance if p.llm_relevance is not None else 0.0,
        reverse=True,
    )

    return scored[:top_k]
