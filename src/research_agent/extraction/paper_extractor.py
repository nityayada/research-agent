from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime

from research_agent.config.settings import settings
from research_agent.extraction.figure_context import build_figure_context, figure_by_key
from research_agent.extraction.graph_extractor import (
    apply_graph,
    extract_architecture_graph,
)
from research_agent.llm.router import LLMAllModelsFailed, get_router
from research_agent.models.schemas import (
    NOT_REPORTED,
    ArchitectureComponent,
    ArchitectureEdge,
    ArchitectureGraph,
    ArchitectureNode,
    ArchitectureRelationship,
    ArchitectureTypology,
    Evidence,
    EvidenceSourceType,
    PaperAnalysisStatus,
    PaperInsight,
    PaperMetadata,
    PaperRole,
    VerificationSource,
    VerificationStatus,
)
from research_agent.storage.db import ANALYSIS_PROMPT_VERSION, ANALYSIS_SCHEMA_VERSION

_log = logging.getLogger(__name__)

# Output caps. These are model-supplied structure, so the bound protects the
# reader from a runaway graph; the honest answer when the model wants 40 nodes
# is a partial graph that says so, not a silently truncated one.
MAX_ARCHITECTURE_COMPONENTS = 8
MAX_GRAPH_NODES = 24
MAX_GRAPH_EDGES = 48
MAX_GRAPH_GROUPS = 6
MAX_GRAPH_NOTES = 4
MAX_EDGE_EVIDENCE_REFS = 4
# A layer count above this is a typo or a misread, not a stack depth.
MAX_REPEAT_COUNT = 100

# Source types that may be backed by a figure rather than by paper text.
_FIGURE_SOURCE_TYPES = frozenset(
    {EvidenceSourceType.FIGURE_OCR, EvidenceSourceType.CAPTION}
)

# Statuses that mean a claim was actually matched against a stored source. Only
# these earn a verified_via, so "unverified" never gets attributed to a reader.
_VERIFIED_STATUSES = frozenset(
    {VerificationStatus.COMPONENT_VERIFIED, VerificationStatus.TEXT_SUPPORTED}
)

# Validation problems carrying this prefix describe a claim no source supports.
# They are handled by pruning the claim, never by spending a repair LLM call —
# see extract_insights for why asking the model to fix them makes things worse.
UNVERIFIED_PREFIX = "Unverified"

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


# Sections where a paper states its own future work. These are tier 4, so they
# never win a deep-pass slot against method/results, but they are the fallback
# when a high-tier section is missing and the only home of author-stated future
# work.
_FUTURE_WORK_KEYWORDS = ("conclusion", "discussion", "future", "outlook", "summary")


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
{figure_context}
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
- "future_work" holds only future work THE AUTHORS state (their own closing
  section, an explicit "we leave X to future work", or a stated next step).
  Copy it from the paper. Leave the list EMPTY when the authors state none —
  never supply your own guess at what the field will do next, and never
  restate the paper's own contribution as future work.
- Every major claim (method, architecture, result, contribution, limitation)
  needs an evidence item: copy a SHORT verbatim span from the supplied text
  as "quote", plus its chunk_id, page, and section.
- Set an evidence item's "source_type" to "figure_ocr" when the claim rests on
  a label DRAWN in one of the diagrams listed above rather than on prose, and
  name that diagram in "figure_id" (e.g. "figure_1"). Use "caption" when the
  claim rests on a figure or table caption. Leave "source_type" as
  "full_text" (or omit it) whenever the paper's own sentences support the
  claim, and always copy a text "quote" in that case. A "figure_ocr" or
  "caption" item with no "figure_id", or whose text is not in that figure, is
  discarded.
- Break the architecture down into its named components in
  "architecture_components". Each component needs: "name" (the component's
  own name, e.g. "Swin Transformer block" or "multi-head self-attention"),
  "typology" (one of encoder, decoder, attention, feedforward, embedding,
  normalization, pooling, positional_encoding, convolution, recurrent,
  mixture_of_experts, other), "role" (one line on what it does in the
  pipeline — data/state it transforms), "description" (a SHORT sentence),
  and a verbatim "quote" + "chunk_id", "page", "section" from the supplied
  text. Never invent a component the text does not name. At most 8 components.
- Every component also needs "source_type" and "figure_id":
  - "source_type": "full_text" when the paper text names it, "figure_ocr"
    when a figure label above is its only evidence, "caption" when the
    figure caption names it, and "inferred" when neither does.
  - "figure_id": the "id" of the figure block the name came from, or "".
  - A name you copied from a figure label must appear in that figure's
    label list. Do not assemble names from parts of two different labels.
- Return an "architecture_graph" for the same architecture: a flat set of
  nodes (id, name, typology, group, role, repeat_count,
  source_type, quote, chunk_id, figure_id) and the edges that connect them
  (source, target, relationship, source_type, quote, chunk_id).
  - "relationship" is one of data_flow, contains, residual, stacked,
    parallel, attends, other.
  - Use short stable ids like "emb", "enc", "attn", "ffn", "addnorm", "dec".
  - "group" names a stage the node belongs to (e.g. "Encoder", "Decoder"),
    "" when it belongs to none.
  - "repeat_count" is the stated repetition count (e.g. 6 for a stack of 6
    identical layers), and null when the paper does not state one.
  - A node's "quote" must be a verbatim span of the paper text naming that
    component, or the verbatim figure label. Use "" only if neither exists,
    and then set "source_type": "inferred".
- The figure labels above prove that a component is DRAWN. They do not show
  direction, order, or wiring. Only add an edge when the paper text states
  the connection. A figure alone never licenses an edge.
- When the paper does not report the whole topology, still return the nodes
  and edges you can support and set "partial": true with a short note in
  "notes" saying what is missing. Never guess a missing connection to make
  the graph look complete. An empty "edges" list is better than a wrong edge.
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
  "architecture_components": [
    {{
      "name": "the component's own name",
      "typology": "attention",
      "role": "what it does in the pipeline",
      "description": "short sentence",
      "quote": "verbatim span naming it",
      "section": "the section name",
      "page": page_number,
      "chunk_id": "the chunk header id",
      "source_type": "full_text | figure_ocr | caption | inferred",
      "figure_id": "figure id it came from, or empty string"
    }}
  ],
  "architecture_graph": {{
    "type": "the architecture family named by the paper, or empty string",
    "groups": ["stage", "names"],
    "partial": true,
    "notes": ["what the graph does not show"],
    "nodes": [
      {{
        "id": "short stable id",
        "name": "the component's own name",
        "typology": "attention",
        "group": "the stage it belongs to, or empty string",
        "role": "what it does in the pipeline",
        "repeat_count": null,
        "source_type": "full_text | figure_ocr | caption | inferred",
        "verification_status": "component_verified | text_supported | inferred | unknown",
        "quote": "verbatim span naming it",
        "section": "the section name",
        "page": page_number,
        "chunk_id": "the chunk header id",
        "figure_id": "figure id it came from, or empty string"
      }}
    ],
    "edges": [
      {{
        "source": "node id",
        "target": "node id",
        "relationship": "data_flow",
        "source_type": "full_text | figure_ocr | caption | inferred",
        "verification_status": "component_verified | text_supported | inferred | unknown",
        "quote": "verbatim span stating the connection",
        "section": "the section name",
        "page": page_number,
        "chunk_id": "the chunk header id"
      }}
    ]
  }},
  "datasets": ["list", "of", "datasets"],
  "baselines": ["list", "of", "baseline", "methods"],
  "metrics": ["list", "of", "evaluation", "metrics"],
  "results": ["reported", "results"],
  "main_contribution": ["key", "contributions"],
  "limitations": ["acknowledged", "limitations"],
  "assumptions": ["underlying", "assumptions"],
  "future_work": ["future", "work", "stated", "authors"],
  "evaluation_summary": "What was measured and what did it show, in one or two sentences?",
  "research_area": ["relevant", "areas"],
  "related_concepts": ["related", "concepts"],
  "paper_role": "one of foundational, core_method, major_improvement, survey, evaluation, application, recent_direction",
  "evidence": [
    {{
      "claim": "a major claim from the paper",
      "field": "which field this supports: problem, research_question, key_idea, method, architecture, results, main_contribution, limitations, or future_work",
      "section": "the section name",
      "page": page_number,
      "chunk_id": "the chunk header id",
      "quote": "verbatim span from the supplied text",
      "source_type": "full_text (default) | figure_ocr | caption",
      "figure_id": "the figure's key, required when source_type is figure_ocr or caption"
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
- future_work: {future_work}

Return a JSON object with the improved values for any of method,
architecture, results, limitations, future_work you can ground in this section
(copy the current value unchanged for the rest), plus evidence items with
verbatim "quote", "chunk_id", "page", and "section" = "{section}":

{{
  "method": "...",
  "architecture": "...",
  "results": ["..."],
  "limitations": ["..."],
  "future_work": ["future work the authors state here, [] if they state none"],
  "evidence": [
    {{"claim": "...", "field": "method|architecture|results|limitations|future_work",
      "section": "{section}", "page": page_number, "chunk_id": "...",
      "quote": "verbatim span"}}
  ]
}}"""


# Characters held back from the request budget for the paper title, the JSON
# envelope around the messages, and tokenizer drift between chars and tokens.
_REQUEST_OVERHEAD_SLACK_CHARS = 400

# Floor for the digest so a very large prompt can never squeeze the paper text
# down to nothing.
_MIN_DIGEST_CHARS = 4000


def extraction_request_overhead_chars(figures: list[dict] | None = None) -> int:
    """Input characters an extraction request spends on anything but paper text.

    The prompt template and the response schema ride along on every call, and
    the figure-label block is added when figures exist. None of them are covered
    by ``LLM_ANALYSIS_CHAR_BUDGET``, but the provider counts all of them against
    the per-request cap, so they have to be budgeted for explicitly. Measured
    from the real objects rather than hand-counted, so editing the prompt or
    schema cannot quietly push the request over the cap.
    """
    prompt_chars = len(json.dumps(_extraction_messages("", "", "full_text", figures)))
    schema_chars = len(json.dumps(_EXTRACTION_SCHEMA))
    return prompt_chars + schema_chars + _REQUEST_OVERHEAD_SLACK_CHARS


def extraction_digest_budget(figures: list[dict] | None = None) -> int:
    """Char budget for the paper-text digest of an extraction request.

    ``build_analysis_digest`` takes this instead of ``LLM_ANALYSIS_CHAR_BUDGET``
    so the sampled paper text plus the fixed prompt/schema overhead stay inside
    one request.
    """
    usable = settings.LLM_EXTRACTION_REQUEST_CHAR_BUDGET - extraction_request_overhead_chars(figures)
    return max(_MIN_DIGEST_CHARS, usable)


def _shrink_for_request(
    text: str, paper_title: str, scope: str, figures: list[dict] | None
) -> list[dict]:
    """Trim paper text to fit the request budget after a context-length error.

    Sizes the trim from the same budget the digest is built to, so a rejected
    request loses only the excess rather than a fixed 40% of the paper.
    """
    smaller = text[: extraction_digest_budget(figures)]
    return _extraction_messages(paper_title, smaller, scope, figures)


def _extraction_messages(
    title: str, paper_text: str, scope: str, figures: list[dict] | None = None
) -> list[dict]:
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
                    figure_context=build_figure_context(figures),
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
        "architecture_components": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "typology": {
                        "type": "string",
                        "enum": [
                            "encoder",
                            "decoder",
                            "attention",
                            "feedforward",
                            "embedding",
                            "normalization",
                            "pooling",
                            "positional_encoding",
                            "convolution",
                            "recurrent",
                            "mixture_of_experts",
                            "other",
                        ],
                    },
                    "role": {"type": "string"},
                    "description": {"type": "string"},
                    "quote": {"type": "string"},
                    "section": {"type": "string"},
                    "page": {"type": ["integer", "null"]},
                    "chunk_id": {"type": "string"},
                    "source_type": {
                        "type": "string",
                        "enum": ["full_text", "figure_ocr", "caption", "inferred"],
                    },
                    "figure_id": {"type": "string"},
                },
                "required": ["name", "typology", "role", "description", "quote"],
            },
        },
        "architecture_graph": {
            "type": "object",
            "properties": {
                "type": {"type": "string"},
                "groups": {"type": "array", "items": {"type": "string"}},
                "partial": {"type": "boolean"},
                "notes": {"type": "array", "items": {"type": "string"}},
                "nodes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "name": {"type": "string"},
                            "typology": {
                                "type": "string",
                                "enum": [
                                    "encoder",
                                    "decoder",
                                    "attention",
                                    "feedforward",
                                    "embedding",
                                    "normalization",
                                    "pooling",
                                    "positional_encoding",
                                    "convolution",
                                    "recurrent",
                                    "mixture_of_experts",
                                    "other",
                                ],
                            },
                            "group": {"type": "string"},
                            "role": {"type": "string"},
                            "repeat_count": {"type": ["integer", "null"]},
                            "source_type": {
                                "type": "string",
                                "enum": ["full_text", "figure_ocr", "caption", "inferred"],
                            },
                            "verification_status": {
                                "type": "string",
                                "enum": [
                                    "component_verified",
                                    "text_supported",
                                    "inferred",
                                    "unknown",
                                ],
                            },
                            "quote": {"type": "string"},
                            "section": {"type": "string"},
                            "page": {"type": ["integer", "null"]},
                            "chunk_id": {"type": "string"},
                            "figure_id": {"type": "string"},
                        },
                        "required": ["id", "name", "quote"],
                    },
                },
                "edges": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "source": {"type": "string"},
                            "target": {"type": "string"},
                            "relationship": {
                                "type": "string",
                                "enum": [
                                    "data_flow",
                                    "contains",
                                    "residual",
                                    "stacked",
                                    "parallel",
                                    "attends",
                                    "other",
                                ],
                            },
                            "source_type": {
                                "type": "string",
                                "enum": ["full_text", "figure_ocr", "caption", "inferred"],
                            },
                            "verification_status": {
                                "type": "string",
                                "enum": [
                                    "component_verified",
                                    "text_supported",
                                    "inferred",
                                    "unknown",
                                ],
                            },
                            "quote": {"type": "string"},
                            "section": {"type": "string"},
                            "page": {"type": ["integer", "null"]},
                            "chunk_id": {"type": "string"},
                        },
                        "required": ["source", "target", "relationship", "quote"],
                    },
                },
            },
        },
        "datasets": {"type": "array", "items": {"type": "string"}},
        "baselines": {"type": "array", "items": {"type": "string"}},
        "metrics": {"type": "array", "items": {"type": "string"}},
        "results": {"type": "array", "items": {"type": "string"}},
        "main_contribution": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
        "assumptions": {"type": "array", "items": {"type": "string"}},
        # Not in "required": a paper that states no future work must be able to
        # say so with an empty list, and demanding the key would only invite
        # the model to manufacture one.
        "future_work": {"type": "array", "items": {"type": "string"}},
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
                    "source_type": {
                        "type": "string",
                        "enum": ["full_text", "figure_ocr", "caption"],
                    },
                    "figure_id": {"type": ["string", "null"]},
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
        "future_work": {"type": "array", "items": {"type": "string"}},
        "architecture_graph": _EXTRACTION_SCHEMA["properties"]["architecture_graph"],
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
                # An unrecognised or absent type falls back to FULL_TEXT, which
                # still has to pass verbatim matching — never to a figure type,
                # which the model would otherwise be able to pick for itself to
                # escape a text check.
                source_type=_parse_source_type(entry.get("source_type")),
                figure_id=str(entry.get("figure_id", "") or "").strip() or None,
            )
        except (TypeError, ValueError):
            continue
        flat.append(evidence)
        field = str(entry.get("field", "") or "general").strip() or "general"
        grouped.setdefault(field, []).append(evidence)
    return flat, grouped


def select_deep_pass_sections(sections: list[dict], limit: int = 3) -> list[str]:
    """Section titles worth a focused second pass: method/results content
    (tier <= 3) with actual text, in document order, capped at `limit`.

    If that leaves a slot unfilled, the conclusion/discussion section is taken
    as a fallback. It is tier 4 so it normally loses to method and results, but
    it is the one place a paper states its own future work — and tier 4 would
    otherwise exclude it from this pass entirely.
    """
    picked: list[str] = []
    deferred: list[str] = []
    for section in sections or []:
        if not isinstance(section, dict):
            continue
        title = section.get("title") or ""
        if not title or not (section.get("content") or "").strip():
            continue
        if title in picked or title in deferred:
            continue
        if _digest_tier(title) <= 3:
            picked.append(title)
        elif any(k in title.casefold() for k in _FUTURE_WORK_KEYWORDS):
            deferred.append(title)
        if len(picked) >= limit:
            return picked[:limit]
    for title in deferred:
        if len(picked) >= limit:
            break
        picked.append(title)
    return picked[:limit]


def _parse_source_type(value: object) -> EvidenceSourceType:
    """Coerce a claimed source type, defaulting to the conservative choice.

    An unrecognised or missing value becomes FULL_TEXT, which still has to pass
    verbatim quote validation, rather than FIGURE_OCR, which would trust a
    source the model chose for itself.
    """
    try:
        return EvidenceSourceType(str(value).strip())
    except ValueError:
        return EvidenceSourceType.FULL_TEXT


def _parse_verification_status(value: object) -> VerificationStatus:
    """Coerce a claimed verification status. The model does not get to grant
    itself COMPONENT_VERIFIED; that level is only ever assigned by the
    validator, so an unrecognised claim lands on INFERRED."""
    try:
        status = VerificationStatus(str(value).strip())
    except ValueError:
        return VerificationStatus.INFERRED
    if status is VerificationStatus.COMPONENT_VERIFIED:
        return VerificationStatus.INFERRED
    return status


def _coerce_repeat_count(value: object) -> int | None:
    """Read a repeat count, refusing to invent one.

    Only a real positive integer is kept. "six" in prose, 0, -1 and 2.5 are
    all dropped: a wrong repeat count silently misreports the model, and the
    paper text is the only place that may set it.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    if not isinstance(value, (int, str)):
        return None
    text = str(value).strip()
    if not text.isdigit():
        return None
    count = int(text)
    return count if 1 <= count <= MAX_REPEAT_COUNT else None


def _parse_components(raw: object) -> list[ArchitectureComponent]:
    """Build ArchitectureComponent objects from raw model output.

    An unknown typology (or a changed vocabulary) is coerced to OTHER rather
    than dropped; a component without a name is not a component and is
    skipped. Quotes are validated against the source text later, like any
    other evidence.
    """
    items = raw if isinstance(raw, list) else []
    components: list[ArchitectureComponent] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "") or "").strip()
        if not name:
            continue
        try:
            typology = ArchitectureTypology(entry.get("typology") or "other")
        except ValueError:
            typology = ArchitectureTypology.OTHER
        components.append(
            ArchitectureComponent(
                name=name,
                typology=typology,
                role=str(entry.get("role", "") or ""),
                description=str(entry.get("description", "") or ""),
                quote=entry.get("quote") or None,
                section=entry.get("section") or None,
                page=entry.get("page"),
                chunk_id=str(entry.get("chunk_id", "") or "").strip() or None,
                source_type=_parse_source_type(entry.get("source_type")),
                figure_id=str(entry.get("figure_id", "") or "").strip() or None,
            )
        )
    return components[:MAX_ARCHITECTURE_COMPONENTS]


def _parse_graph(raw: object) -> ArchitectureGraph | None:
    """Build an ArchitectureGraph from raw model output, or None if there is no
    graph to speak of.

    Structure is only ever pruned here; truth is decided later by the evidence
    evaluator, which can both drop an edge and downgrade a node. Nodes without
    an id or a name cannot be referenced meaningfully, so they go. An edge
    naming a node that was not returned is dropped rather than pointing at
    nothing.
    """
    if not isinstance(raw, dict):
        return None
    raw_nodes = raw.get("nodes")
    raw_edges = raw.get("edges")
    if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
        return None

    nodes: list[ArchitectureNode] = []
    seen: set[str] = set()
    renamed = 0
    for entry in raw_nodes[:MAX_GRAPH_NODES]:
        if not isinstance(entry, dict):
            continue
        node_id = _node_id(entry.get("id"))
        name, derived = _node_display_name(entry, node_id)
        if not node_id or not name or node_id in seen:
            continue
        renamed += derived
        seen.add(node_id)
        try:
            typology = ArchitectureTypology(entry.get("typology") or "other")
        except ValueError:
            typology = ArchitectureTypology.OTHER
        nodes.append(
            ArchitectureNode(
                id=node_id,
                name=name,
                typology=typology,
                group=str(entry.get("group", "") or "").strip(),
                role=str(entry.get("role", "") or "").strip(),
                description=str(entry.get("description", "") or "").strip(),
                repeat_count=_coerce_repeat_count(entry.get("repeat_count")),
                source_type=_parse_source_type(entry.get("source_type")),
                verification_status=_parse_verification_status(
                    entry.get("verification_status")
                ),
                quote=str(entry.get("quote", "") or "").strip() or None,
                section=entry.get("section") or None,
                page=entry.get("page"),
                chunk_id=str(entry.get("chunk_id", "") or "").strip() or None,
                figure_id=str(entry.get("figure_id", "") or "").strip() or None,
            )
        )
    if not nodes:
        return None
    if renamed:
        # Worth logging: gpt-oss models routinely satisfy the schema's "required"
        # list loosely and describe a node's function in `role` while omitting
        # `name` entirely. Dropping those nodes throws away quote-verified
        # structure — the dedicated graph call on 1706.03762 returned eleven of
        # them and lost every one.
        _log.info(
            "graph: %d node(s) arrived without a name; named from their id",
            renamed,
        )

    edges: list[ArchitectureEdge] = []
    edge_keys: set[tuple[str, str, str]] = set()
    for entry in raw_edges[:MAX_GRAPH_EDGES]:
        if not isinstance(entry, dict):
            continue
        source = _node_id(entry.get("source"))
        target = _node_id(entry.get("target"))
        if not source or not target or source == target:
            continue
        if source not in seen or target not in seen:
            # A dangling endpoint is a claim about something not in the graph.
            continue
        try:
            relationship = ArchitectureRelationship(entry.get("relationship") or "other")
        except ValueError:
            relationship = ArchitectureRelationship.OTHER
        key = (source, target, relationship.value)
        if key in edge_keys:
            continue
        edge_keys.add(key)
        edges.append(
            ArchitectureEdge(
                id=f"{source}__{relationship.value}__{target}",
                source=source,
                target=target,
                relationship=relationship,
                source_type=_parse_source_type(entry.get("source_type")),
                verification_status=_parse_verification_status(
                    entry.get("verification_status")
                ),
                quote=str(entry.get("quote", "") or "").strip() or None,
                section=entry.get("section") or None,
                page=entry.get("page"),
                chunk_id=str(entry.get("chunk_id", "") or "").strip() or None,
                evidence_refs=_as_str_list(entry.get("evidence_refs"))[:MAX_EDGE_EVIDENCE_REFS],
            )
        )

    return ArchitectureGraph(
        type=str(raw.get("type", "") or "").strip(),
        groups=_as_str_list(raw.get("groups"))[:MAX_GRAPH_GROUPS],
        partial=bool(raw.get("partial", False)),
        notes=_as_str_list(raw.get("notes"))[:MAX_GRAPH_NOTES],
        nodes=nodes,
        edges=edges,
    )


def _node_id(value: object) -> str:
    """Normalise a node id to the short form used as the graph key."""
    return re.sub(r"[^a-z0-9_]+", "_", str(value or "").strip().lower()).strip("_")


def _node_display_name(entry: dict, node_id: str) -> tuple[str, int]:
    """Best available display name for a node, and whether it had to be derived.

    A node missing its `name` is still real structure when it carries a quote
    that passes evidence checking — and gpt-oss models drop the field often,
    because they consider `role` to have said it. Discarding such a node loses
    verified wiring, so fall back to the model's own id in readable form
    ("enc_self_attn" -> "Enc Self Attn"). The id is the model's word for the
    block, not an invention, and the evidence rules downstream are unchanged.

    Returns ``(name, 1)`` when derived, ``(name, 0)`` when the model gave it.
    """
    name = str(entry.get("name", "") or "").strip()
    if name:
        return name, 0
    if not node_id:
        return "", 0
    words = [w for w in re.split(r"[_\-]+", node_id) if w]
    if not words:
        return "", 0
    readable = " ".join(w if w.isupper() else w.capitalize() for w in words)
    role = str(entry.get("role", "") or "").strip()
    if role:
        # The role is the model's own one-line description of the block. Keep it
        # visible rather than burying it in the id we had to invent a name from.
        readable = f"{readable} ({role})"
    return readable, 1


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
        architecture_components=_parse_components(result.get("architecture_components")),
        architecture_graph=_parse_graph(result.get("architecture_graph")),
        datasets=_as_str_list(result.get("datasets")),
        baselines=_as_str_list(result.get("baselines")),
        metrics=_as_str_list(result.get("metrics")),
        results=_as_str_list(result.get("results")),
        main_contribution=_as_str_list(result.get("main_contribution")),
        limitations=_as_str_list(result.get("limitations")),
        assumptions=_as_str_list(result.get("assumptions")),
        future_work=_as_str_list(result.get("future_work")),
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
    figures: list[dict] | None = None,
) -> PaperInsight:
    """Analyze a paper with the LLM router; raise on failure (never fake it).

    Returns a validated PaperInsight with model/provider provenance. Raises
    LLMAllModelsFailed when every chain model fails, ExtractionInvalidError
    when the output fails validation even after the bounded repair call.
    Callers (workflow nodes) convert these into failed-status records with a
    labelled abstract fallback — the extractor itself never substitutes one.

    ``deep_pass_sections`` optionally names sections for a second, focused
    analysis pass whose grounded values overwrite weaker digest values.

    ``figures`` are the stored figure records for this paper. They are folded
    into the same single extraction call as a bounded, provenance-labelled
    block, and then used again by the validator to check any figure-sourced
    claim against the stored OCR text. No extra LLM call is made for them.
    """
    router = get_router()
    # The node now hands us a digest sized for the *graph* call, which carries
    # more paper than this call can. Truncate to this call's own request budget
    # rather than LLM_ANALYSIS_CHAR_BUDGET, which no longer describes what fits.
    text = (document_text or "")[: extraction_digest_budget(figures)]
    messages = _extraction_messages(paper.title, text, scope, figures)

    def _shrink(msgs: list[dict]) -> list[dict]:
        return _shrink_for_request(text, paper.title, scope, figures)

    result, provenance = await router.complete_json(
        messages,
        _EXTRACTION_SCHEMA,
        max_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
        temperature=0.5,
        stage="extract",
        paper_id=paper.paper_id,
        on_context_length=_shrink,
    )
    insight, problems = _validate_and_prune(
        _build_insight(paper, result, provenance, scope), text, figures
    )

    if problems and scope == "full_text" and any(not p.startswith(UNVERIFIED_PREFIX) for p in problems):
        # Bounded repair: one call with the validation problems spelled out.
        # Still invalid -> fail honestly.
        #
        # Not pinned to the model that produced the unusable answer. A response
        # that parses but omits most required fields (observed on gpt-oss-120b,
        # which returned seven keys and no evidence) is a property of that model
        # on this prompt, so re-asking it identically just burns a call. The
        # repair instead walks the chain, which is the router's existing
        # behaviour for a bad answer and is what lets a healthy fallback model
        # serve a paper the leader cannot.
        #
        # "Unverified" problems are excluded on purpose. They report a claim the
        # paper simply does not support — most often a component or connection
        # read off a figure, where OCR proves a label exists but the text never
        # states the wiring. Asking the model to fix those invites it to invent
        # a quote, which is the exact failure this pipeline exists to prevent.
        # The claim is dropped instead, and the analysis continues.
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
                    "quotes copied exactly from the supplied text. Every field "
                    "listed as required must be present, even if the value is "
                    "an empty list."
                ),
            },
        ]
        try:
            repaired, provenance = await router.complete_json(
                repair_messages,
                _EXTRACTION_SCHEMA,
                max_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
                temperature=0.5,
                stage="extract_repair",
                paper_id=paper.paper_id,
            )
            insight, problems = _validate_and_prune(
                _build_insight(paper, repaired, provenance, scope), text, figures
            )
        except LLMAllModelsFailed as exc:
            raise ExtractionInvalidError([*problems, f"repair failed: {exc}"]) from exc

    if problems and all(p.startswith(UNVERIFIED_PREFIX) for p in problems):
        # Every remaining problem is an unsupported claim rather than a malformed
        # answer. The claim is already dropped, so the analysis stands; record
        # the pruning so the omission is visible rather than silent.
        _log.info(
            "extract %s: dropped %d unverified claim(s): %s",
            paper.paper_id,
            len(problems),
            "; ".join(problems[:3]),
        )

    if problems:
        raise ExtractionInvalidError(problems)

    if deep_pass_sections and section_texts:
        insight = await _deep_pass(paper, insight, section_texts, deep_pass_sections)

    # The graph call gets the UNTRUNCATED digest: it is a single-purpose request
    # with a small schema, so it can carry more paper than the field-extraction
    # call above. Its quotes are then checked against the same text it saw.
    insight = await _attach_standalone_graph(
        paper, insight, document_text, scope, figures, router=router
    )
    return insight


async def _attach_standalone_graph(
    paper: PaperMetadata,
    insight: PaperInsight,
    document_text: str,
    scope: str,
    figures: list[dict] | None,
    router=None,
) -> PaperInsight:
    """Replace the in-call graph with a dedicated graph call's answer.

    The field-extraction call has to satisfy ~20 fields and a graph at once, and
    the model spends its budget on the prose: measured on 1706.03762 it returned
    5 nodes where the figure's OCR names 9, never citing the figure. A second,
    single-purpose call gets a small schema and a larger digest for the same
    per-request budget, so it recovers the components the combined call drops.

    Precedence and failure: the dedicated call wins when it yields a graph that
    survives evidence checking, and the in-call graph is kept otherwise — which
    includes every failure mode, since the graph call never raises. A paper that
    has a thin graph is better than a paper with no analysis, and no graph
    problem here can fail the fields that already validated.
    """
    raw, _provenance = await extract_architecture_graph(
        paper, document_text, scope, figures, router=router
    )
    if raw is None:
        return insight

    graph = _parse_graph(raw)
    if graph is None:
        _log.info(
            "graph %s: standalone call returned no usable nodes; keeping the in-call graph",
            paper.paper_id,
        )
        return insight

    before = insight.architecture_graph
    # Do NOT pre-assign the graph onto the copy. apply_graph attaches the pruned
    # graph itself and leaves the field None when nothing survives, so seeding it
    # here would smuggle an unpruned, unverified graph straight past that check.
    candidate = insight.model_copy()
    updated = apply_graph(candidate, graph, document_text, figures)
    if updated.architecture_graph is None:
        return insight

    if before is None or _graph_is_richer(updated.architecture_graph, before):
        _log.info(
            "graph %s: standalone call kept (%d node(s), %d edge(s))",
            paper.paper_id,
            len(updated.architecture_graph.nodes),
            len(updated.architecture_graph.edges),
        )
        return updated
    _log.info(
        "graph %s: standalone call was thinner (%d/%d vs %d/%d node/edge); keeping the in-call graph",
        paper.paper_id,
        len(updated.architecture_graph.nodes),
        len(updated.architecture_graph.edges),
        len(before.nodes),
        len(before.edges),
    )
    return insight


def _graph_is_richer(candidate: ArchitectureGraph, incumbent: ArchitectureGraph) -> bool:
    """Whether the dedicated call's graph beats what the combined call produced.

    Edges are weighted above nodes because a node is cheap and an edge is the
    claim that needs the paper's wording to justify. Counting either alone
    would let a graph of many trivially-supported blocks displace one that
    actually states the wiring.
    """
    return (
        len(candidate.edges) * 2 + len(candidate.nodes)
        > len(incumbent.edges) * 2 + len(incumbent.nodes)
    )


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
                            future_work=insight.future_work,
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
        for field in ("results", "limitations", "future_work"):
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


def _strip_intra_word_hyphens(text: str) -> str:
    """Remove intra-word hyphens so "pre-train" and "pre train" both compare
    equal (PDF line breaks not yet repaired, or the model re-inserting a real
    hyphen). Everything else must still match verbatim."""
    return re.sub(r"(?<=[a-z0-9])-\s?(?=[a-z0-9])", "", text)


def _quote_matches(quote: str, source_normalized: str) -> bool:
    """True when the quote occurs verbatim (trailing sentence punctuation
    tolerated: a quote ending "... task." matches source "... task, ...")."""
    normalized = _normalize_text(quote).rstrip(".!?;:,")
    if not normalized:
        return False
    if normalized in source_normalized:
        return True
    # Hyphen-tolerant second pass: intra-word hyphens on either side are
    # ignored ("representa- tion" from a PDF line break or a "pre-train"
    # quote both collapse to the same token). Not a paraphrase escape hatch —
    # every other character must still match verbatim.
    return _strip_intra_word_hyphens(normalized) in _strip_intra_word_hyphens(
        source_normalized
    )


def validate_insights(
    insight: PaperInsight,
    source_text: str = "",
    figures: list[dict] | None = None,
) -> list[str]:
    """Validate a structured insight.

    Required fields must be present (the NOT_REPORTED sentinel counts as an
    honest answer, not a gap). When source_text is given, every evidence
    quote must occur verbatim in it — a fabricated quote fails validation so
    invented claims can never be stored.

    Figure-sourced claims are checked against the stored figure rows instead:
    a component may legitimately cite an OCR label that no amount of text
    searching would find. The distinction matters in both directions — text
    quotes are never excused by a figure, and a figure label never vouches for
    a connection between two components.
    """
    errors: list[str] = []
    required_fields = ["problem", "research_question", "key_idea", "method", "architecture"]
    for field in required_fields:
        value = getattr(insight, field)
        if not value or not isinstance(value, str):
            errors.append(f"Missing or invalid required field: {field}")
    if insight.source_scope == "full_text" and not insight.evidence:
        errors.append("Full-text analysis without any evidence")
    # Built before the evidence loop: a figure-backed claim is judged against the
    # figure store even when no text was supplied, which is exactly the case
    # that used to hard-reject a true claim.
    figure_index = figure_by_key(figures)
    ocr_texts = _figure_ocr_texts(figures)
    if source_text or figures:
        normalized = _normalize_text(source_text)
        seen: set[int] = set()
        items = list(insight.evidence)
        for grouped in (insight.field_evidence or {}).values():
            items.extend(grouped)
        for evidence in items:
            if id(evidence) in seen:
                continue
            seen.add(id(evidence))
            problem = _evidence_problem(evidence, normalized, figure_index, ocr_texts)
            if problem:
                errors.append(problem)
    figure_index = figure_by_key(figures)
    ocr_texts = _figure_ocr_texts(figures)
    for component in insight.architecture_components:
        if component.source_type in _FIGURE_SOURCE_TYPES:
            error = _check_figure_claim(
                component.quote,
                component.figure_id,
                figure_index,
                ocr_texts,
                name=component.name,
            )
            if error:
                errors.append(f"Unverified architecture component ({component.name}): {error}")
        elif component.quote and source_text and not _quote_matches(
            component.quote, _normalize_text(source_text)
        ):
            errors.append(
                f"Unverified architecture quote ({component.name}): {component.quote[:80]}..."
            )
    if insight.architecture_graph is not None:
        errors.extend(
            _validate_graph(
                insight.architecture_graph,
                source_text,
                figure_index,
                ocr_texts,
                _figure_source_texts(figures),
            )
        )
    return errors


def _validate_graph(
    graph: ArchitectureGraph,
    source_text: str,
    figure_index: dict[str, dict],
    ocr_texts: dict[str, str],
    source_texts: dict[str, dict[str, str]] | None = None,
) -> list[str]:
    """Check every graph node and edge against a stored source.

    Nodes are graded, not merely accepted or rejected: a label found in a
    figure's OCR text is component-verified (the block is demonstrably drawn),
    a name in the paper text is text-supported, and a name supported by
    neither stays inferred so the UI can label it as unconfirmed.

    Edges get no such credit. A connection needs a verbatim span of paper text,
    because that is the only source that states direction or membership. An
    edge citing a figure is downgraded to unknown and kept as a dashed,
    explicitly unconfirmed hint, or dropped when it has no support at all.

    ``source_texts`` is the unflattened per-source breakdown. It is optional so
    callers that only need verification keep working; without it nodes verify
    exactly as before and simply carry no ``verified_via``.
    """
    errors: list[str] = []
    normalized = _normalize_text(source_text) if source_text else ""
    known_ids: set[str] = set()
    for node in graph.nodes:
        known_ids.add(node.id)
        in_text = bool(node.quote) and _quote_matches(node.quote, normalized)
        # Only a node that claims figure provenance is judged against the figure
        # store. Running the figure check on every node would demand a figure_id
        # the paper text never needed, and would mark ordinary text-backed
        # components as unverified.
        claims_figure = node.source_type in _FIGURE_SOURCE_TYPES
        if not in_text and not claims_figure:
            # An architecture component is usually a *drawn label*, not a prose
            # span, so a text-only check rejects most real ones (BERT kept 2 of
            # its nodes). Figures store their own drawn text, so a name that
            # occurs there is a label the paper really does contain. Attribute
            # it to that figure and let the normal figure check judge it --
            # nothing is accepted here that the pruner would not independently
            # keep. Only when the model claimed no figure: declared provenance
            # is never overwritten, so a wrong figure_id stays auditable.
            attributed = _attribute_node_to_figure(node.name, ocr_texts)
            if attributed:
                node.source_type = EvidenceSourceType.FIGURE_OCR
                node.figure_id = attributed
                claims_figure = True
        figure_error = (
            _check_figure_claim(
                node.quote, node.figure_id, figure_index, ocr_texts, name=node.name
            )
            if claims_figure
            else None
        )
        if in_text and not figure_error:
            node.verification_status = VerificationStatus.TEXT_SUPPORTED
        elif claims_figure and not figure_error:
            node.verification_status = VerificationStatus.COMPONENT_VERIFIED
        else:
            node.verification_status = VerificationStatus.INFERRED
            errors.append(
                f"Unverified architecture node ({node.name}): no verbatim source span"
            )
            if figure_error:
                # A figure claim the stored OCR contradicts establishes nothing at
                # all, which is weaker than a plausible structural guess.
                node.verification_status = VerificationStatus.UNKNOWN
                errors.append(
                    f"Unverified architecture node ({node.name}): {figure_error}"
                )
        # Name the source that actually held the label. A node that verified only
        # because a vision model read it is recorded as such, so the self-confirming
        # cases are countable instead of being indistinguishable inside the
        # COMPONENT_VERIFIED bucket. Only a node that verified gets a source.
        if node.verification_status in _VERIFIED_STATUSES and source_texts is not None:
            node.verified_via = attribute_verification_source(
                node.name, node.quote, node.figure_id, source_texts, normalized
            )
        if node.figure_id and node.figure_id not in figure_index:
            errors.append(
                f"Unverified architecture node ({node.name}): unknown figure {node.figure_id}"
            )

    for edge in graph.edges:
        if edge.source not in known_ids or edge.target not in known_ids:
            errors.append(
                f"Unverified architecture edge: {edge.source} -> {edge.target} "
                "references a node that is not in the graph"
            )
            continue
        if edge.quote and normalized and _quote_matches(edge.quote, normalized):
            edge.verification_status = VerificationStatus.TEXT_SUPPORTED
        else:
            # A figure can show two blocks next to each other; it cannot say
            # which feeds which. Without a text span the edge stays unconfirmed.
            edge.verification_status = VerificationStatus.INFERRED
            errors.append(
                f"Unverified architecture edge: {edge.source} -> {edge.target} "
                f"({edge.relationship.value}) is not stated in the paper text"
            )
    # Nodes resting on a vision read verify themselves, so they are surfaced by
    # name rather than left inside the COMPONENT_VERIFIED bucket where a wrong
    # label looks exactly like a right one. These are not failures: the node
    # holds up, it just has no independent check behind it.
    self_confirmed = vision_only_nodes(graph)
    for node in self_confirmed:
        errors.append(
            f"Vision-only architecture node ({node.name}): verified solely by "
            f"{node.verified_via.value} on figure {node.figure_id}, needs review"
        )
    if self_confirmed:
        # The caller logs only the first few problems, which would bury every
        # other message behind these, so they also get a line of their own.
        _log.info(
            "graph: %d node(s) supported only by a vision read: %s",
            len(self_confirmed),
            ", ".join(sorted({node.name for node in self_confirmed})),
        )
    return errors


def _name_tokens(name: str) -> list[str]:
    """Significant words of a component name, for token-coverage matching.

    Drops the maths decoration that surrounds a drawn label: a figure writes
    "Eq" or "E_q" where the prose says "Eq(.)", and requiring those characters
    to line up would reject a component that is plainly drawn there. Words of
    three characters or fewer carry no discriminating power and go too.
    """
    cleaned = _normalize_text(name).casefold()
    cleaned = cleaned.replace("(·)", " ").replace("(", " ").replace(")", " ")
    cleaned = _strip_intra_word_hyphens(cleaned)
    return [t for t in re.split(r"[^a-z0-9]+", cleaned) if len(t) > 3]


# Labels that appear in almost any diagram, so matching them proves nothing.
# Deliberately excludes real components like "attention" or "encoder".
_GENERIC_LABELS = frozenset(
    {
        "input", "output", "model", "data", "layer", "block", "step", "value",
        "score", "loss", "index", "table", "phase", "stage", "level", "node",
        "token", "text", "image", "query", "result", "weight", "state",
    }
)


def _attribute_node_to_figure(name: str | None, ocr_texts: dict[str, str]) -> str | None:
    """Return the figure whose stored text contains this component's label.

    Matching is strict substring first, then token coverage, because a name
    typed from prose and a label read off a drawing rarely agree character for
    character ("Question encoder Eq(.)" vs a figure's "Question Encoder").

    The two paths are guarded differently. An exact occurrence is already
    specific -- "Add & Norm" identifies one box even though its only substantial
    word is "norm" -- so it only has to avoid the bare generic words that any
    axis label or box header supplies. Token coverage is the looser path and
    therefore demands two or more substantial words, so a component cannot be
    credited by sharing a single common word with an unrelated figure.
    """
    if not name:
        return None
    normalized = _normalize_text(name).casefold()
    if not normalized or normalized.strip() in _GENERIC_LABELS:
        return None
    tokens = _name_tokens(name)
    squashed = _strip_intra_word_hyphens(normalized)
    coverable = len(tokens) >= 2
    for figure_id in sorted(ocr_texts):
        searchable = ocr_texts[figure_id]
        if not searchable:
            continue
        haystack = _normalize_text(searchable).casefold()
        if normalized in haystack:
            return figure_id
        if squashed in _strip_intra_word_hyphens(haystack):
            return figure_id
        # Every substantial token must be present, so one shared generic word
        # cannot carry the match on its own.
        if coverable and all(t in haystack for t in tokens):
            return figure_id
    return None


def _check_figure_claim(
    quote: str | None,
    figure_id: str | None,
    figure_index: dict[str, dict],
    ocr_texts: dict[str, str],
    name: str | None = None,
) -> str | None:
    """Return a problem string when a figure-sourced claim is not supported.

    What a figure can establish is that *a block with a given name is drawn*.
    That is the weakest claim available and the only one OCR can honestly
    support, so it is checked first: the name must occur in the figure's stored
    OCR text or caption. A model that attached a prose sentence as the quote
    for a figure-read block (observed on the Attention paper, where "Multi-Head
    Attention" is a drawn label but the quote was the surrounding discussion)
    is therefore still verified — the name is what was actually read off the
    figure, and dropping the node would lose a real component over a cosmetic
    mismatch.

    A quote present in the figure counts too, and is what a caption-sourced
    claim relies on. Everything else fails: the check runs against stored rows,
    never against anything the model asserted about itself.
    """
    if not quote and not name:
        return "figure-sourced claim has no quote or name"
    if not figure_id:
        return "figure-sourced claim has no figure_id"
    if figure_id not in figure_index:
        return f"unknown figure {figure_id}"
    searchable = ocr_texts.get(figure_id, "")
    if not searchable:
        return f"figure {figure_id} has no OCR text to verify against"
    if name and _label_present(name, searchable):
        return None
    if quote and _quote_matches(quote, searchable):
        return None
    return f"neither the name nor the quote appears in figure {figure_id}"


def _label_present(name: str, searchable: str) -> bool:
    """True when a drawn label matches ``name``.

    Compared case-insensitively and on collapsed spacing, because a figure
    label is read as words off a raster while the component name is typed from
    the paper's prose. Intra-word hyphen and space differences are tolerated:
    the figure writes "Multi- Head" where the text writes "multi-head".
    """
    normalized = _normalize_text(name).casefold()
    if not normalized:
        return False
    haystack = _normalize_text(searchable).casefold()
    if normalized in haystack:
        return True
    # "Multi-Head Attention" drawn as "Multi- Head" on one line and "Attention"
    # on the next: hyphens and line breaks both have to go before either side
    # can be compared, in that order.
    squashed = _strip_intra_word_hyphens(normalized)
    if squashed in _strip_intra_word_hyphens(haystack):
        return True
    # Punctuation is not the only difference. A name typed from prose can carry
    # a modifier the drawing omits ("Scaled Dot-Product Attention" against a box
    # labelled "Attention"), and rejecting that discards a component the figure
    # plainly contains. Requiring *every* significant token keeps this from
    # crediting a name that merely shares one common word with the figure.
    tokens = _name_tokens(name)
    return len(tokens) >= 2 and all(t in haystack for t in tokens)


def _figure_ocr_texts(figures: list[dict] | None) -> dict[str, str]:
    """Searchable text per figure key, for figure-sourced claim checks.

    The caption is included alongside the OCR: a claim whose source is
    ``caption`` names a block the way the paper's own caption words it, and
    verifying it against the raster labels alone would reject a true claim.

    ``vision_text`` joins the same bag for the same reason and by the same rules.
    A vision model reading a cropped region is one more source of *labels*, so
    its output has to be verified exactly like Tesseract's: it can make a drawn
    component component-verified, and because edges never read this mapping, it
    cannot make a connection verified.
    """
    texts: dict[str, str] = {}
    for figure in figures or []:
        key = figure.get("figure_key")
        if not key:
            continue
        parts = [
            str(figure.get("ocr_text") or ""),
            str(figure.get("text_text") or ""),
            str(figure.get("vision_text") or ""),
            str(figure.get("caption") or ""),
        ]
        joined = "\n".join(p for p in parts if p)
        if joined:
            texts[str(key)] = joined
    return texts


# Figure row fields, in the order a node's label is looked for. The order is the
# whole point: it decides what gets recorded as verified_via when several
# sources could have produced the same label. Independent sources win over the
# self-confirming one, so a diagram label that Tesseract also read is never
# reported as vision-only and never has to be reviewed by hand.
_SOURCE_FIELDS: tuple[tuple[str, str], ...] = (
    ("text_text", VerificationSource.FIGURE_TEXT_LAYER),
    ("ocr_text", VerificationSource.FIGURE_OCR),
    ("caption", VerificationSource.CAPTION),
    ("vision_text", VerificationSource.FIGURE_VISION),
)


def _figure_source_texts(figures: list[dict] | None) -> dict[str, dict[str, str]]:
    """Per-source figure text, keeping each source separate.

    ``_figure_ocr_texts`` deliberately flattens OCR, the PDF text layer, the
    caption and vision output into one searchable bag, because a claim backed by
    any of them should verify. That flattening is exactly what makes provenance
    unrecoverable afterwards, so this keeps the breakdown alongside it rather
    than replacing it. Matching behaviour is untouched.
    """
    texts: dict[str, dict[str, str]] = {}
    for figure in figures or []:
        key = figure.get("figure_key")
        if not key:
            continue
        per_source = {
            field: str(figure.get(field) or "")
            for field, _ in _SOURCE_FIELDS
            if figure.get(field)
        }
        if per_source:
            texts[str(key)] = per_source
    return texts


def attribute_verification_source(
    name: str | None,
    quote: str | None,
    figure_id: str | None,
    source_texts: dict[str, dict[str, str]],
    normalized_paper_text: str = "",
) -> VerificationSource | None:
    """Which stored source actually contained this label, or None.

    Resolved from the stored rows, never from what the model claimed. Paper text
    is checked first because a label the paper writes out in prose needs no
    figure to corroborate it, and the remaining figure sources are consulted in
    ``_SOURCE_FIELDS`` order so vision output only wins when nothing else
    independently holds the label.

    The quote is accepted as a caption-sourced match only: a quote drawn from the
    paper body belongs to ``paper_text``, and a quote matched against the
    flattened figure bag is not attributable to one reader.
    """
    if not name and not quote:
        return None
    if normalized_paper_text and quote and _quote_matches(quote, normalized_paper_text):
        return VerificationSource.PAPER_TEXT
    per_source = source_texts.get(str(figure_id or ""), {})
    if not per_source:
        return None
    for field, source in _SOURCE_FIELDS:
        searchable = per_source.get(field, "")
        if not searchable:
            continue
        if name and _label_present(name, searchable):
            return source
        if quote and field == "caption" and _quote_matches(quote, searchable):
            return VerificationSource.CAPTION
    return None


def vision_only_nodes(graph: ArchitectureGraph | None) -> list[ArchitectureNode]:
    """Nodes whose only support is a vision model's reading of a crop.

    These are the claims worth reviewing by hand. Every other source can be
    checked against an artifact independent of the component itself, but
    ``vision_text`` produced the label and then confirms it, so a wrong label
    verifies cleanly and is indistinguishable from a right one by status alone.
    """
    if graph is None:
        return []
    return [
        node
        for node in graph.nodes
        if node.verified_via == VerificationSource.FIGURE_VISION
    ]


def _evidence_problem(
    evidence: Evidence,
    normalized: str,
    figure_index: dict[str, dict],
    ocr_texts: dict[str, str],
) -> str | None:
    """Why this evidence item is unsupported, or None when it holds up.

    A figure-backed claim is judged against the stored figure — a label drawn
    inside a diagram is genuinely absent from the PDF text layer, so requiring
    a verbatim text span would report a true claim as fabricated. Every other
    source type must still produce a span that occurs verbatim in the text.

    Shared by validate_insights and _drop_unverified_evidence so an item cannot
    be rejected as an error and then kept as valid, or vice versa.
    """
    if evidence.source_type in _FIGURE_SOURCE_TYPES:
        return _check_figure_claim(
            evidence.quote,
            evidence.figure_id,
            figure_index,
            ocr_texts,
            name=evidence.claim,
        )
    if evidence.quote and not _quote_matches(evidence.quote, normalized):
        return f"Unverified evidence quote: {evidence.quote[:80]}..."
    return None


def _drop_unverified_evidence(
    insight: PaperInsight,
    source_text: str,
    figures: list[dict] | None = None,
) -> PaperInsight:
    """Remove evidence items whose quote does not verify verbatim.

    A paraphrased or elided "quote" is not evidence — but the field values may
    still be correct, so only the item is dropped (never the whole insight).
    Every stored evidence item therefore carries a verified verbatim span.
    """
    normalized = _normalize_text(source_text or "")
    figure_index = figure_by_key(figures)
    ocr_texts = _figure_ocr_texts(figures)
    # Same rule the validator applies, so an item can never be reported as an
    # error and then survive the prune — or be pruned with no error recorded.
    kept = [e for e in insight.evidence if not _evidence_problem(e, normalized, figure_index, ocr_texts)]
    dropped = len(insight.evidence) - len(kept)
    dropped_components = 0
    kept_components: list[ArchitectureComponent] = []
    for component in insight.architecture_components:
        if component.source_type in _FIGURE_SOURCE_TYPES:
            # A figure claim is judged by the figure store, not by text search.
            if _check_figure_claim(
                component.quote, component.figure_id, figure_index, ocr_texts
            ):
                dropped_components += 1
                continue
        elif component.quote and not _quote_matches(component.quote, normalized):
            # The quote is unverifiable. The component itself may still be real,
            # so keep it and drop only the unsupported span, exactly as an
            # unverifiable evidence quote is handled.
            component.quote = None
            dropped_components += 1
        kept_components.append(component)
    insight.architecture_components = kept_components
    insight.architecture_graph = _prune_unverified_graph(
        insight.architecture_graph, normalized, figure_index, ocr_texts
    )
    if dropped or dropped_components:
        _log.warning(
            "extract %s: dropped %d unverified evidence quote(s) and %d unverified "
            "architecture component/quote(s)",
            insight.paper_id,
            dropped,
            dropped_components,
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


def _prune_unverified_graph(
    graph: ArchitectureGraph | None,
    normalized_text: str,
    figure_index: dict[str, dict],
    ocr_texts: dict[str, str],
) -> ArchitectureGraph | None:
    """Remove graph structure no stored source supports, then say so in-band.

    A node whose name is in neither the paper text nor any stored figure is a
    guess, so it goes. An edge with no verbatim text span is also removed:
    showing it would assert a connection the paper never made. What survives
    then has ``partial`` set and a note explaining the omission, so the diagram
    presents itself as a partial reconstruction rather than the paper's figure
    reproduced exactly.
    """
    if graph is None:
        return None

    kept_nodes: list[ArchitectureNode] = []
    for node in graph.nodes:
        # _FIGURE_SOURCE_TYPES, not FIGURE_OCR alone: a CAPTION-sourced node was
        # graded against the figure store by _validate_graph but then fell to
        # the text branch here, so it was pruned for a quote the validator had
        # already accepted.
        if node.source_type in _FIGURE_SOURCE_TYPES:
            # Pass name= as _validate_graph does. Without it a node the
            # validator accepted because its NAME appears in the figure was
            # pruned here, because only its quote was ever tried.
            if _check_figure_claim(
                node.quote, node.figure_id, figure_index, ocr_texts, name=node.name
            ):
                continue
        elif not node.quote or not _quote_matches(node.quote, normalized_text):
            if node.figure_id and not _check_figure_claim(
                node.quote, node.figure_id, figure_index, ocr_texts
            ):
                # Figure-backed even though it declared itself text-sourced.
                pass
            else:
                continue
        kept_nodes.append(node)

    kept_ids = {node.id for node in kept_nodes}
    dropped_nodes = len(graph.nodes) - len(kept_nodes)
    kept_edges = [
        edge
        for edge in graph.edges
        if edge.source in kept_ids
        and edge.target in kept_ids
        and edge.quote
        and _quote_matches(edge.quote, normalized_text)
    ]
    dropped_edges = len(graph.edges) - len(kept_edges)

    if not kept_nodes:
        # Nothing survived. A graph of zero nodes is not a graph; the prose
        # architecture field remains the honest answer.
        _log.info(
            "extract: dropping architecture graph (%d node(s), %d edge(s) unverified)",
            dropped_nodes,
            dropped_edges,
        )
        return None

    graph.nodes = kept_nodes
    graph.edges = kept_edges
    graph.groups = [group for group in graph.groups if any(n.group == group for n in kept_nodes)]
    if dropped_nodes or dropped_edges:
        graph.partial = True
        reason = []
        if dropped_nodes:
            reason.append(f"{dropped_nodes} component(s) not found in any source")
        if dropped_edges:
            reason.append(f"{dropped_edges} connection(s) not stated in the paper text")
        note = f"Diagram is partial: {'; '.join(reason)}."
        if note not in graph.notes:
            graph.notes = [note, *graph.notes][:MAX_GRAPH_NOTES]
    elif not kept_edges and graph.nodes:
        graph.partial = True
        note = "Diagram is partial: the paper does not state the connections between these components."
        if note not in graph.notes:
            graph.notes = [note, *graph.notes][:MAX_GRAPH_NOTES]
    return graph


def _validate_and_prune(
    insight: PaperInsight,
    source_text: str,
    figures: list[dict] | None = None,
) -> tuple[PaperInsight, list[str]]:
    """Validate; when the only problems are unverified claims, drop those
    items and re-validate instead of failing (or repairing) the whole paper."""
    problems = validate_insights(insight, source_text=source_text, figures=figures)
    if problems and all(p.startswith(UNVERIFIED_PREFIX) for p in problems):
        insight = _drop_unverified_evidence(insight, source_text, figures)
        problems = validate_insights(insight, source_text=source_text, figures=figures)
    return insight, problems
