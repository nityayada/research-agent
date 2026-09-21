from __future__ import annotations

from research_agent.config.settings import settings
from research_agent.llm.client import LLMClient

_EXPANSION_PROMPT = """Given a research topic, generate {n} related search queries that would help discover relevant academic papers on arXiv.

Rules:
- Each query should be a concise phrase or sentence, not the original topic itself.
- Queries should cover different angles: methods, applications, problem statements, survey terms.
- Do NOT drift too far from the original topic.
- Output only a JSON array of strings.

Original topic:
"{topic}"

Generate {n} related queries."""

_RULE_BASED_SUFFIXES = [
    " methods",
    " survey",
    " applications",
    " approaches",
    " recent advances",
]


def rule_based_expansion(topic: str, n: int = 4) -> list[str]:
    queries: list[str] = [topic]
    for suffix in _RULE_BASED_SUFFIXES:
        if len(queries) >= n:
            break
        queries.append(topic + suffix)
    while len(queries) < n:
        queries.append(topic + " approaches")
    return queries[:n]


async def expand_queries(topic: str, n: int = 6) -> list[str]:
    if not settings.LLM_API_KEY:
        return rule_based_expansion(topic, n)

    client = LLMClient()
    try:
        result = await client.complete_json(
            messages=[
                {
                    "role": "system",
                    "content": "You are an academic research assistant that generates search queries.",
                },
                {"role": "user", "content": _EXPANSION_PROMPT.format(topic=topic, n=n)},
            ],
            response_schema={
                "type": "object",
                "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                "required": ["queries"],
            },
            max_tokens=512,
            temperature=0.5,
            retries=2,
        )
        queries = result.get("queries", [])
        if not queries:
            return rule_based_expansion(topic, n)
        return [str(q).strip() for q in queries if str(q).strip()][:n]
    except Exception:  # noqa: BLE001
        return rule_based_expansion(topic, n)
