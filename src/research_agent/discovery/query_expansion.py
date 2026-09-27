from __future__ import annotations

from research_agent.config.settings import settings
from research_agent.llm.router import get_router

_EXPANSION_PROMPT = """Given a research topic, generate {n} related search queries that would help discover relevant academic papers on arXiv.

Rules:
- Each query should be a concise phrase or sentence, not the original topic itself.
- Queries should cover different angles: methods, applications, problem statements, survey terms.
- Do NOT drift too far from the original topic.

Also list up to 3 EXACT titles of the most-cited / canonical founding papers for this
topic that MUST be included. For a topic naming a concrete architecture, method, or
technique, this is the paper that introduced or benchmarked it (e.g. for the topic
"Transformer" this includes "Attention Is All You Need"). Return titles verbatim.

Original topic:
"{topic}"

Return a JSON object:
{{
  "queries": ["...", "{n} related queries..."],
  "canonical_titles": ["...", "up to 3 exact paper titles..."]
}}"""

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


def _fallback(topic: str, n: int, error: str | None = None) -> dict:
    # The "error" key is how the pipeline learns *why* it fell back: an
    # empty canonical_titles list without a reason hid a dead LLM model.
    return {"queries": rule_based_expansion(topic, n), "canonical_titles": [], "error": error}


async def expand_queries(topic: str, n: int = 6) -> dict:
    if not settings.LLM_API_KEY:
        return _fallback(
            topic,
            n,
            "no LLM_API_KEY configured; used rule-based queries (no canonical titles)",
        )

    router = get_router()
    try:
        result, _prov = await router.complete_json(
            # Single user message (persona merged in): gpt-oss-class models
            # are instructed to avoid system prompts on Groq.
            messages=[
                {
                    "role": "user",
                    "content": (
                        "You are an academic research assistant that generates search queries.\n\n"
                        + _EXPANSION_PROMPT.format(topic=topic, n=n)
                    ),
                },
            ],
            response_schema={
                "type": "object",
                "properties": {
                    "queries": {"type": "array", "items": {"type": "string"}},
                    "canonical_titles": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["queries", "canonical_titles"],
            },
            max_tokens=768,
            temperature=0.5,
            stage="expand_queries",
        )
        queries = result.get("queries", [])
        if not queries:
            return _fallback(topic, n, "LLM returned no queries")
        canonical = [str(q).strip() for q in result.get("canonical_titles", []) if str(q).strip()]
        return {
            "queries": [str(q).strip() for q in queries if str(q).strip()][:n],
            "canonical_titles": canonical[:3],
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return _fallback(topic, n, f"{type(exc).__name__}: {exc}")
