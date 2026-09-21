from __future__ import annotations

from research_agent.llm.client import LLMClient
from research_agent.models.schemas import Evidence, PaperInsight, PaperMetadata, PaperRole

_EXTRACTION_PROMPT = """Given the full text of an academic paper, extract structured research information.

Paper Title: "{title}"

Paper Text:
{paper_text}

Extract the following fields as a JSON object:

{{
  "problem": "What problem does this paper solve?",
  "research_question": "What is the main research question?",
  "key_idea": "What is the core idea or insight?",
  "method": "What method or approach is used?",
  "architecture": "What is the architectural design?",
  "datasets": ["list", "of", "datasets"],
  "baselines": ["list", "of", "baseline", "methods"],
  "metrics": ["list", "of", "evaluation", "metrics"],
  "results": ["summary", "of", "key", "results"],
  "main_contribution": ["key", "contributions"],
  "limitations": ["acknowledged", "limitations"],
  "assumptions": ["underlying", "assumptions"],
  "research_area": ["relevant", "areas"],
  "related_concepts": ["related", "concepts"],
  "paper_role": "one of foundational, core_method, major_improvement, survey, evaluation, application, recent_direction",
  "evidence": [
    {{
      "claim": "a claim from the paper",
      "section": "the section name",
      "page": page_number
    }}
  ]
}}

Return only the JSON object."""


async def extract_insights(
    paper: PaperMetadata,
    document_text: str,
    document_sections: list[dict] | None = None,
) -> PaperInsight:
    client = LLMClient()

    try:
        result = await client.complete_json(
            messages=[
                {
                    "role": "system",
                    "content": "You are an academic research analyst that extracts structured information from papers.",
                },
                {
                    "role": "user",
                    "content": _EXTRACTION_PROMPT.format(
                        title=paper.title, paper_text=document_text[:5000]
                    ),
                },
            ],
            response_schema={
                "type": "object",
                "properties": {
                    "problem": {"type": "string"},
                    "research_question": {"type": "string"},
                    "key_idea": {"type": "string"},
                    "method": {"type": "string"},
                    "architecture": {"type": "string"},
                    "datasets": {"type": "array", "items": {"type": "string"}},
                    "baselines": {"type": "array", "items": {"type": "string"}},
                    "metrics": {"type": "array", "items": {"type": "string"}},
                    "results": {"type": "array", "items": {"type": "string"}},
                    "main_contribution": {"type": "array", "items": {"type": "string"}},
                    "limitations": {"type": "array", "items": {"type": "string"}},
                    "assumptions": {"type": "array", "items": {"type": "string"}},
                    "research_area": {"type": "array", "items": {"type": "string"}},
                    "related_concepts": {"type": "array", "items": {"type": "string"}},
                    "paper_role": {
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
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "claim": {"type": "string"},
                                "section": {"type": "string"},
                                "page": {"type": "integer"},
                            },
                            "required": ["claim", "section", "page"],
                        },
                    },
                },
                "required": [
                    "problem",
                    "research_question",
                    "key_idea",
                    "method",
                    "architecture",
                    "datasets",
                    "baselines",
                    "metrics",
                    "results",
                    "main_contribution",
                    "limitations",
                    "assumptions",
                    "research_area",
                    "related_concepts",
                    "paper_role",
                    "evidence",
                ],
            },
            max_tokens=4096,
            temperature=0.2,
            retries=3,
        )

        evidence = [
            Evidence(
                claim=e.get("claim", ""),
                section=e.get("section", ""),
                page=e.get("page"),
                paper_id=paper.paper_id,
            )
            for e in result.get("evidence", [])
        ]

        paper_role_str = result.get("paper_role", "application")
        try:
            paper_role = PaperRole(paper_role_str)
        except ValueError:
            paper_role = PaperRole.APPLICATION

        return PaperInsight(
            paper_id=paper.paper_id,
            title=paper.title,
            year=_extract_year(paper.published_date),
            problem=result.get("problem", ""),
            research_question=result.get("research_question", ""),
            key_idea=result.get("key_idea", ""),
            method=result.get("method", ""),
            architecture=result.get("architecture", ""),
            datasets=result.get("datasets", []),
            baselines=result.get("baselines", []),
            metrics=result.get("metrics", []),
            results=result.get("results", []),
            main_contribution=result.get("main_contribution", []),
            limitations=result.get("limitations", []),
            assumptions=result.get("assumptions", []),
            research_area=result.get("research_area", []),
            related_concepts=result.get("related_concepts", []),
            paper_role=paper_role,
            evidence=evidence,
        )
    except Exception:  # noqa: BLE001
        return PaperInsight(
            paper_id=paper.paper_id,
            title=paper.title,
            year=_extract_year(paper.published_date),
        )


def _extract_year(published_date: str | None) -> int | None:
    if not published_date or len(published_date) < 4:
        return None
    try:
        return int(published_date[:4])
    except ValueError:
        return None


def validate_insights(insight: PaperInsight) -> list[str]:
    errors: list[str] = []
    required_fields = ["problem", "research_question", "key_idea", "method", "architecture"]
    for field in required_fields:
        value = getattr(insight, field)
        if not value or not isinstance(value, str):
            errors.append(f"Missing or invalid required field: {field}")
    return errors
