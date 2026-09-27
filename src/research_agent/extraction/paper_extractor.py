from __future__ import annotations

import logging
import re
from datetime import UTC, datetime

from research_agent.config.settings import settings
from research_agent.llm.router import LLMAllModelsFailed, get_router
from research_agent.models.schemas import (
    NOT_REPORTED,
    Evidence,
    PaperAnalysisStatus,
    PaperInsight,
    PaperMetadata,
    PaperRole,
)
from research_agent.storage.db import ANALYSIS_PROMPT_VERSION, ANALYSIS_SCHEMA_VERSION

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


class ExtractionInvalidError(ValueError):
    """The LLM answered but the structured output failed validation (even
    after the bounded repair call). The paper must be marked failed — never
    stored as if it were analyzed."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("extraction failed validation: " + "; ".join(problems[:5]))


_EXTRACTION_PROMPT = """You are analyzing {scope_label} to extract structured research information.
Analyze ONLY the text supplied below — never use outside knowledge about this paper.

Paper Title: "{title}"

Paper Text (chunks carry [page | section | chunk_id] headers — cite them):
{paper_text}

Rules (follow all of them):
- Distinguish abstract information from full-text information. If a claim
  comes only from the abstract, say so in the claim.
- State the research question verbatim when the paper states it explicitly.
  Otherwise infer it ONLY when clearly supported, and append "(inferred)".
- Identify actual contributions, the real methodology, and the architecture
  or model EXACTLY as described. Never claim a method was used unless the
  text supports it.
- Extract actual datasets, baselines, and metrics by name. Never invent
  experimental numbers, scores, or table values.
- Identify limitations and assumptions the paper itself states or clearly implies.
- Every major claim (method, architecture, result, contribution, limitation)
  needs an evidence item: copy a SHORT verbatim span from the supplied text
  as "quote", plus its chunk_id, page, and section.
- When the paper does not explicitly report something, write exactly:
  Not explicitly reported in the paper.
  Never leave a required field empty and never write a placeholder dash.
- Keep every string a single short sentence and every list at most 4 items.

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
  "results": ["reported", "results"],
  "main_contribution": ["key", "contributions"],
  "limitations": ["acknowledged", "limitations"],
  "assumptions": ["underlying", "assumptions"],
  "evaluation_summary": "What was measured and what did it show, in one or two sentences?",
  "research_area": ["relevant", "areas"],
  "related_concepts": ["related", "concepts"],
  "paper_role": "one of foundational, core_method, major_improvement, survey, evaluation, application, recent_direction",
  "evidence": [
    {{
      "claim": "a major claim from the paper",
      "field": "which field this supports: problem, research_question, key_idea, method, architecture, results, main_contribution, or limitations",
      "section": "the section name",
      "page": page_number,
      "chunk_id": "the chunk header id",
      "quote": "verbatim span from the supplied text"
    }}
  ]
}}

Include at most 6 evidence items, at least one each for method, results, and
main_contribution when the text supports them. Return only the JSON object."""

_ABSTRACT_ONLY_LABEL = (
    "ONLY ITS ABSTRACT (full text is unavailable — every field you cannot "
    "determine from the abstract alone must be exactly "
    "'Not explicitly reported in the paper.', and evidence must not invent "
    "page numbers: use page 1 with the section Abstract)"
)
_FULL_TEXT_LABEL = "the supplied full text of an academic paper"

_DEEP_PASS_PROMPT = """You are re-examining ONE section of an academic paper to deepen its structured analysis.
Use ONLY the section text below — never outside knowledge.

Paper Title: "{title}"
Section: "{section}"

Section Text:
{section_text}

Current values (improve ONLY where the section text clearly supports more):
- method: {method}
- architecture: {architecture}
- results: {results}
- limitations: {limitations}

Return a JSON object with the improved values for any of method,
architecture, results, limitations you can ground in this section (copy the
current value unchanged for the rest), plus evidence items with verbatim
"quote", "chunk_id", "page", and "section" = "{section}":

{{
  "method": "...",
  "architecture": "...",
  "results": ["..."],
  "limitations": ["..."],
  "evidence": [
    {{"claim": "...", "field": "method|architecture|results|limitations",
      "section": "{section}", "page": page_number, "chunk_id": "...",
      "quote": "verbatim span"}}
  ]
}}"""


def _extraction_messages(title: str, paper_text: str, scope: str) -> list[dict]:
    scope_label = _ABSTRACT_ONLY_LABEL if scope == "abstract_only" else _FULL_TEXT_LABEL
    return [
        {
            "role": "user",
            "content": (
                "You are an academic research analyst that extracts "
                "structured information from papers.\n\n"
                + _EXTRACTION_PROMPT.format(
                    scope_label=scope_label,
                    title=title,
                    paper_text=paper_text,
                )
            ),
        },
    ]


_EXTRACTION_SCHEMA = {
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
        "evaluation_summary": {"type": "string"},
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
                    "field": {"type": "string"},
                    "section": {"type": "string"},
                    "page": {"type": ["integer", "null"]},
                    "chunk_id": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["claim"],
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
        "evaluation_summary",
        "research_area",
        "related_concepts",
        "paper_role",
        "evidence",
    ],
}

_DEEP_PASS_SCHEMA = {
    "type": "object",
    "properties": {
        "method": {"type": "string"},
        "architecture": {"type": "string"},
        "results": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
        "evidence": _EXTRACTION_SCHEMA["properties"]["evidence"],
    },
    "required": ["method", "architecture", "results", "limitations", "evidence"],
}


def _as_str_list(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _parse_evidence(raw: object, paper_id: str) -> tuple[list[Evidence], dict[str, list[Evidence]]]:
    """Build Evidence objects and the field grouping. Malformed items are
    skipped here (validation decides whether the result is still usable)."""
    flat: list[Evidence] = []
    grouped: dict[str, list[Evidence]] = {}
    items = raw if isinstance(raw, list) else []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        try:
            evidence = Evidence(
                claim=str(entry.get("claim", "") or ""),
                section=entry.get("section") or None,
                page=entry.get("page"),
                chunk_id=entry.get("chunk_id") or None,
                quote=entry.get("quote") or None,
                source_paper_id=paper_id,
            )
        except (TypeError, ValueError):
            continue
        flat.append(evidence)
        field = str(entry.get("field", "") or "general").strip() or "general"
        grouped.setdefault(field, []).append(evidence)
    return flat, grouped


def select_deep_pass_sections(sections: list[dict], limit: int = 3) -> list[str]:
    """Section titles worth a focused second pass: method/results content
    (tier <= 3) with actual text, in document order, capped at `limit`."""
    picked: list[str] = []
    for section in sections or []:
        if not isinstance(section, dict):
            continue
        title = section.get("title") or ""
        if not title or not (section.get("content") or "").strip():
            continue
        if _digest_tier(title) <= 3 and title not in picked:
            picked.append(title)
        if len(picked) >= limit:
            break
    return picked


def _build_insight(
    paper: PaperMetadata,
    result: dict,
    provenance: dict,
    scope: str,
) -> PaperInsight:
    """Assemble a validated-shape PaperInsight from raw model output."""
    evidence, field_evidence = _parse_evidence(result.get("evidence"), paper.paper_id)
    paper_role_str = result.get("paper_role", "application")
    try:
        paper_role = PaperRole(paper_role_str)
    except ValueError:
        paper_role = PaperRole.APPLICATION
    return PaperInsight(
        paper_id=paper.paper_id,
        title=paper.title,
        year=_extract_year(paper.published_date),
        problem=result.get("problem", "") or "",
        research_question=result.get("research_question", "") or "",
        key_idea=result.get("key_idea", "") or "",
        method=result.get("method", "") or "",
        architecture=result.get("architecture", "") or "",
        datasets=_as_str_list(result.get("datasets")),
        baselines=_as_str_list(result.get("baselines")),
        metrics=_as_str_list(result.get("metrics")),
        results=_as_str_list(result.get("results")),
        main_contribution=_as_str_list(result.get("main_contribution")),
        limitations=_as_str_list(result.get("limitations")),
        assumptions=_as_str_list(result.get("assumptions")),
        evaluation_summary=result.get("evaluation_summary", "") or "",
        research_area=_as_str_list(result.get("research_area")),
        related_concepts=_as_str_list(result.get("related_concepts")),
        paper_role=paper_role,
        evidence=evidence,
        field_evidence=field_evidence,
        status=PaperAnalysisStatus.ANALYSIS_COMPLETE,
        source_scope=scope,  # type: ignore[assignment]
        model=provenance.get("model"),
        provider=provenance.get("provider"),
        analyzed_at=datetime.now(UTC).isoformat(),
        schema_version=ANALYSIS_SCHEMA_VERSION,
        prompt_version=ANALYSIS_PROMPT_VERSION,
    )


async def extract_insights(
    paper: PaperMetadata,
    document_text: str,
    document_sections: list[dict] | None = None,
    scope: str = "full_text",
    section_texts: dict[str, str] | None = None,
    deep_pass_sections: list[str] | None = None,
) -> PaperInsight:
    """Analyze a paper with the LLM router; raise on failure (never fake it).

    Returns a validated PaperInsight with model/provider provenance. Raises
    LLMAllModelsFailed when every chain model fails, ExtractionInvalidError
    when the output fails validation even after the bounded repair call.
    Callers (workflow nodes) convert these into failed-status records with a
    labelled abstract fallback — the extractor itself never substitutes one.

    ``deep_pass_sections`` optionally names sections for a second, focused
    analysis pass whose grounded values overwrite weaker digest values.
    """
    router = get_router()
    text = (document_text or "")[: settings.LLM_ANALYSIS_CHAR_BUDGET]
    messages = _extraction_messages(paper.title, text, scope)

    def _shrink(msgs: list[dict]) -> list[dict]:
        smaller = text[: max(4000, int(len(text) * 0.6))]
        return _extraction_messages(paper.title, smaller, scope)

    result, provenance = await router.complete_json(
        messages,
        _EXTRACTION_SCHEMA,
        max_tokens=2048,
        temperature=0.5,
        stage="extract",
        paper_id=paper.paper_id,
        on_context_length=_shrink,
    )
    insight, problems = _validate_and_prune(_build_insight(paper, result, provenance, scope), text)

    if problems and scope == "full_text":
        # Bounded repair: one call pinned to the producing model with the
        # validation problems spelled out. Still invalid -> fail honestly.
        _log.warning(
            "extract %s: validation failed (%s); attempting one repair",
            paper.paper_id,
            "; ".join(problems[:3]),
        )
        repair_messages = [
            *messages,
            {
                "role": "user",
                "content": (
                    "Your previous JSON had these problems:\n"
                    + "\n".join(f"- {p}" for p in problems[:8])
                    + "\nReturn the corrected JSON object only, with verbatim "
                    "quotes copied exactly from the supplied text."
                ),
            },
        ]
        pinned = (provenance.get("provider", ""), provenance.get("model", ""))
        try:
            repaired, provenance = await router.complete_json(
                repair_messages,
                _EXTRACTION_SCHEMA,
                max_tokens=2048,
                temperature=0.5,
                stage="extract_repair",
                paper_id=paper.paper_id,
                pinned=pinned,
            )
            insight, problems = _validate_and_prune(
                _build_insight(paper, repaired, provenance, scope), text
            )
        except LLMAllModelsFailed as exc:
            raise ExtractionInvalidError([*problems, f"repair failed: {exc}"]) from exc

    if problems:
        raise ExtractionInvalidError(problems)

    if deep_pass_sections and section_texts:
        insight = await _deep_pass(paper, insight, section_texts, deep_pass_sections)
    return insight


async def _deep_pass(
    paper: PaperMetadata,
    insight: PaperInsight,
    section_texts: dict[str, str],
    sections: list[str],
) -> PaperInsight:
    """Focused second pass over priority sections; grounded values overwrite
    weaker digest values (never NOT_REPORTED, never empties)."""
    router = get_router()
    for section in sections:
        section_text = (section_texts.get(section) or "").strip()
        if not section_text:
            continue
        try:
            result, _prov = await router.complete_json(
                [
                    {
                        "role": "user",
                        "content": _DEEP_PASS_PROMPT.format(
                            title=paper.title,
                            section=section,
                            section_text=section_text[: settings.LLM_ANALYSIS_CHAR_BUDGET // 3],
                            method=insight.method,
                            architecture=insight.architecture,
                            results=insight.results,
                            limitations=insight.limitations,
                        ),
                    }
                ],
                _DEEP_PASS_SCHEMA,
                max_tokens=1024,
                temperature=0.5,
                stage="extract_deep",
                paper_id=paper.paper_id,
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning("extract %s: deep pass on %s failed: %s", paper.paper_id, section, exc)
            continue
        for field in ("method", "architecture"):
            value = (result.get(field) or "").strip()
            current = getattr(insight, field) or ""
            if value and value != NOT_REPORTED and (not current or current == NOT_REPORTED):
                setattr(insight, field, value)
        for field in ("results", "limitations"):
            values = [v for v in _as_str_list(result.get(field)) if v != NOT_REPORTED]
            if values:
                merged = list(getattr(insight, field) or [])
                for value in values:
                    if value not in merged:
                        merged.append(value)
                setattr(insight, field, merged[:6])
        extra, grouped = _parse_evidence(result.get("evidence"), paper.paper_id)
        if extra:
            insight.evidence = [*insight.evidence, *extra]
            for field, items in grouped.items():
                insight.field_evidence.setdefault(field, []).extend(items)
    return insight


def build_failed_insight(paper: PaperMetadata, error: str, category: str) -> PaperInsight:
    """Failed-status record with a LABELLED abstract fallback.

    The abstract-derived text is honest about its scope and excluded from
    completeness math and theme input by contract (nodes enforce this) — it
    exists so the paper page can show something truthful instead of blanks.
    """
    base = _metadata_insight(paper)
    base.status = PaperAnalysisStatus.ANALYSIS_FAILED
    base.source_scope = "abstract_only"
    base.is_metadata_only = True
    base.analysis_error = error[:400]
    base.analysis_fail_category = category
    parts = []
    if base.problem:
        parts.append(f"Problem (from abstract): {base.problem}")
    if base.key_idea:
        parts.append(f"Key idea (from abstract): {base.key_idea}")
    base.abstract_only_summary = " ".join(parts) or paper.abstract or paper.title
    return base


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


def _normalize_text(text: str) -> str:
    """Normalize for quote verification: Unicode NFKC, common dash/quote
    confusables folded to ASCII (PDF extractors emit U+2011 etc. where models
    emit "-"), whitespace collapsed."""
    import unicodedata

    text = unicodedata.normalize("NFKC", text)
    text = text.translate(
        {
            0x2010: "-",
            0x2011: "-",
            0x2012: "-",
            0x2013: "-",
            0x2014: "-",
            0x2212: "-",
            0x2018: "'",
            0x2019: "'",
            0x201C: '"',
            0x201D: '"',
            0x00A0: " ",
        }
    )
    return " ".join(text.split())


def _quote_matches(quote: str, source_normalized: str) -> bool:
    """True when the quote occurs verbatim (trailing sentence punctuation
    tolerated: a quote ending "... task." matches source "... task, ...")."""
    normalized = _normalize_text(quote).rstrip(".!?;:,")
    return bool(normalized) and normalized in source_normalized


def validate_insights(insight: PaperInsight, source_text: str = "") -> list[str]:
    """Validate a structured insight.

    Required fields must be present (the NOT_REPORTED sentinel counts as an
    honest answer, not a gap). When source_text is given, every evidence
    quote must occur verbatim in it — a fabricated quote fails validation so
    invented claims can never be stored.
    """
    errors: list[str] = []
    required_fields = ["problem", "research_question", "key_idea", "method", "architecture"]
    for field in required_fields:
        value = getattr(insight, field)
        if not value or not isinstance(value, str):
            errors.append(f"Missing or invalid required field: {field}")
    if insight.source_scope == "full_text" and not insight.evidence:
        errors.append("Full-text analysis without any evidence")
    if source_text:
        normalized = _normalize_text(source_text)
        seen: set[int] = set()
        items = list(insight.evidence)
        for grouped in (insight.field_evidence or {}).values():
            items.extend(grouped)
        for evidence in items:
            if id(evidence) in seen:
                continue
            seen.add(id(evidence))
            if evidence.quote and not _quote_matches(evidence.quote, normalized):
                errors.append(f"Unverified evidence quote: {evidence.quote[:80]}...")
    return errors


def _drop_unverified_evidence(insight: PaperInsight, source_text: str) -> PaperInsight:
    """Remove evidence items whose quote does not verify verbatim.

    A paraphrased or elided "quote" is not evidence — but the field values may
    still be correct, so only the item is dropped (never the whole insight).
    Every stored evidence item therefore carries a verified verbatim span.
    """
    normalized = _normalize_text(source_text or "")
    kept = [e for e in insight.evidence if not e.quote or _quote_matches(e.quote, normalized)]
    dropped = len(insight.evidence) - len(kept)
    if dropped:
        _log.warning(
            "extract %s: dropped %d unverified evidence quote(s)",
            insight.paper_id,
            dropped,
        )
    keep_ids = {id(e) for e in kept}
    insight.evidence = kept
    insight.field_evidence = {
        field: [e for e in items if id(e) in keep_ids]
        for field, items in (insight.field_evidence or {}).items()
    }
    insight.field_evidence = {
        field: items for field, items in insight.field_evidence.items() if items
    }
    return insight


def _validate_and_prune(insight: PaperInsight, source_text: str) -> tuple[PaperInsight, list[str]]:
    """Validate; when the only problems are unverified quotes, drop those
    items and re-validate instead of failing (or repairing) the whole paper."""
    problems = validate_insights(insight, source_text=source_text)
    if problems and all(p.startswith("Unverified evidence quote") for p in problems):
        insight = _drop_unverified_evidence(insight, source_text)
        problems = validate_insights(insight, source_text=source_text)
    return insight, problems
