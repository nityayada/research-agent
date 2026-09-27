from __future__ import annotations

import logging
import re

from research_agent.config.settings import settings
from research_agent.llm.client import LLMClient
from research_agent.models.schemas import Evidence, PaperInsight, PaperMetadata, PaperRole

_log = logging.getLogger(__name__)

# Sections that never help analysis (bibliography, thanks, appendices).
_DIGEST_EXCLUDED = ("references", "acknowledg", "appendix")

# Keyword tiers for digest selection, checked in order (lower = earlier).
_DIGEST_TIERS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (0, ("abstract",)),
    (1, ("introduction",)),
    (
        2,
        (
            "method",
            "architect",
            "model",
            "approach",
            "training",
            "network",
            "implement",
            "design",
        ),
    ),
    (
        3,
        (
            "result",
            "experiment",
            "evaluat",
            "ablation",
            "benchmark",
            "pars",
            "comparison",
        ),
    ),
    (
        4,
        (
            "conclusion",
            "discussion",
            "limitation",
            "future",
            "summary",
        ),
    ),
    (
        5,
        (
            "background",
            "related",
            "preliminar",
            "prior work",
        ),
    ),
)


def _digest_tier(section: str | None) -> int:
    """Priority tier of a section heading (lower = more analysis value)."""
    name = (section or "").casefold()
    if any(excluded in name for excluded in _DIGEST_EXCLUDED):
        return 99
    for tier, keywords in _DIGEST_TIERS:
        if any(keyword in name for keyword in keywords):
            return tier
    return 2  # preamble / unknown sections read early


def build_analysis_digest(chunks: list[dict], budget_chars: int | None = None) -> dict:
    """Select section-aware chunks up to a character budget for one LLM call.

    Round-robin across sections in tier order, so the digest always covers
    the whole paper (abstract -> method -> results -> conclusion) instead of
    only its first 3000 characters. Each chunk is rendered with an explicit
    [page | section | chunk_id] header so the model can cite real evidence.
    Returns {"digest", "chunk_ids", "coverage"}; never raises.
    """
    try:
        budget = budget_chars if budget_chars is not None else settings.LLM_ANALYSIS_CHAR_BUDGET
        usable = [
            chunk
            for chunk in chunks
            if isinstance(chunk, dict)
            and (chunk.get("text") or "").strip()
            and _digest_tier(chunk.get("section")) < 99
        ]
        by_section: dict[str, list[dict]] = {}
        for chunk in usable:
            by_section.setdefault(chunk.get("section") or "preamble", []).append(chunk)
        ranked = sorted(
            by_section,
            key=lambda name: (_digest_tier(name), usable.index(by_section[name][0])),
        )
        selected: list[dict] = []
        used = 0
        depth = 0
        while used < budget:
            progressed = False
            for name in ranked:
                section_chunks = by_section[name]
                if depth < len(section_chunks):
                    chunk = section_chunks[depth]
                    # Always take at least one chunk when chunks exist.
                    if not selected or used + len(chunk["text"]) + 40 <= budget:
                        selected.append(chunk)
                        used += len(chunk["text"]) + 40
                        progressed = True
            if not progressed:
                break
            depth += 1
        parts = [
            f"[p.{chunk['page']} | {chunk.get('section') or 'preamble'} | {chunk['chunk_id']}]"
            f"\n{chunk['text']}"
            for chunk in selected
        ]
        taken = {id(chunk) for chunk in selected}
        coverage = {
            name: [sum(1 for c in lst if id(c) in taken), len(lst)]
            for name, lst in by_section.items()
        }
        return {
            "digest": "\n\n".join(parts),
            "chunk_ids": [chunk["chunk_id"] for chunk in selected],
            "coverage": coverage,
        }
    except Exception as exc:  # noqa: BLE001
        _log.warning("build_analysis_digest failed: %s", exc)
        return {"digest": "", "chunk_ids": [], "coverage": {}}


_EXTRACTION_PROMPT = """Given the full text of an academic paper, extract structured research information.

Paper Title: "{title}"

Paper Text:
{paper_text}

Extract the following fields as a JSON object. Keep every string a single
short sentence and every list at most 4 items:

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

Include at most 3 evidence items. Return only the JSON object."""


async def extract_insights(
    paper: PaperMetadata,
    document_text: str,
    document_sections: list[dict] | None = None,
) -> PaperInsight:
    client = LLMClient()

    try:
        result = await client.complete_json(
            # Single user message (persona merged in): gpt-oss-class models
            # are instructed to avoid system prompts on Groq.
            messages=[
                {
                    "role": "user",
                    "content": (
                        "You are an academic research analyst that extracts "
                        "structured information from papers.\n\n"
                        + _EXTRACTION_PROMPT.format(
                            title=paper.title,
                            # Section-aware digest (page/section/chunk headers
                            # included) up to the analysis budget — never the
                            # old blind 3000-char truncation that cut every
                            # paper off mid-introduction.
                            paper_text=document_text[: settings.LLM_ANALYSIS_CHAR_BUDGET],
                        )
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
            max_tokens=2048,
            temperature=0.5,
            retries=3,
        )

        evidence_data = result.get("evidence") or []
        if not isinstance(evidence_data, list):
            evidence_data = []
        evidence = []
        for e in evidence_data:
            try:
                evidence.append(
                    Evidence(
                        claim=e.get("claim", ""),
                        section=e.get("section", ""),
                        page=e.get("page"),
                        source_paper_id=paper.paper_id,
                    )
                )
            except (TypeError, ValueError):
                continue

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
    except Exception as exc:  # noqa: BLE001
        # Surface why extraction failed so a degraded landscape is diagnosable
        # (missing API key, provider errors, oversized output, ...) instead of
        # silently producing an insight with only paper_id/title/year.
        _log.error(
            "extraction failed, returning metadata-only insight (paper_id=%s): %s",
            paper.paper_id,
            f"{type(exc).__name__}: {exc}",
        )
        return _metadata_insight(paper)


def _sentences(text: str) -> list[str]:
    """Split prose into sentence-like chunks. The lookahead only breaks after
    sentence-ending punctuation followed by a capital/digit, so abbreviations
    like "e.g." or "et al." stay intact."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", " ".join(text.split()))
    return [part.strip() for part in parts if part.strip()]


def _metadata_insight(paper: PaperMetadata) -> PaperInsight:
    """Metadata-derived PaperInsight used when LLM extraction is unavailable.

    Only honestly-derivable content is filled — the abstract's opening
    sentences as ``problem`` and its closing sentences as ``key_idea`` (the
    contribution is usually stated there) — so a degraded run still renders a
    useful page without inventing technical details.
    """
    abstract = " ".join((paper.abstract or "").split())
    sentences = _sentences(abstract)
    opening = sentences[:2]
    # Closing sentences form the key idea, but never overlap the opening: with
    # exactly 3 sentences only the last belongs to the idea, with 4+ the last
    # two do, and a 1-2 sentence abstract has no separate key idea.
    if len(sentences) >= 4:
        closing = sentences[-2:]
    elif len(sentences) == 3:
        closing = [sentences[-1]]
    else:
        closing = []
    return PaperInsight(
        paper_id=paper.paper_id,
        title=paper.title,
        year=_extract_year(paper.published_date),
        problem=" ".join(opening) or abstract[:300] or paper.title,
        key_idea=" ".join(closing),
        is_metadata_only=True,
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
