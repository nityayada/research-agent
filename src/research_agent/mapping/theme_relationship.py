"""Theme and relationship detection, with every output checked against the corpus.

Both stages used to end in a deterministic fallback: on an LLM failure, or on an
empty result, they grouped papers by `research_area` and emitted a confident-
looking taxonomy. Nothing in those themes was read from any paper -- they were a
restatement of the input, presented in the same shape as a real finding, so a
quota error and a successful analysis were indistinguishable on screen.

The rule here is that a theme or relationship either has a paper behind it or it
is not emitted. Failure yields an empty set plus a recorded reason, which the UI
can show as a cause instead of dressing up a symptom.
"""

from __future__ import annotations

import json

from research_agent.config.settings import settings
from research_agent.llm.router import get_router
from research_agent.models.schemas import (
    Evidence,
    PaperInsight,
    Relationship,
    RelationshipBasis,
    ResearchTheme,
)

# Vocabulary the relationship schema advertises. Kept in one place because the
# prompt, the JSON schema, and the validator all have to agree: a relation the
# schema rejects and a relation the validator drops are the same bug twice.
RELATION_TYPES = (
    "introduces",
    "extends",
    "improves",
    "builds_on",
    "compares_with",
    "evaluates",
    "addresses",
    "alternative_to",
)

# Relations that assert a direction in time. A 2023 paper cannot "extend" a
# 2017 one, so a reversed edge is a fabricated lineage and is dropped.
_TIME_FORWARD = {"extends", "improves", "builds_on"}

# A dense all-pairs graph is the same failure as the old fallback wearing a
# different hat, so the counts are bounded.
MAX_THEMES = 8
MAX_RELATIONSHIPS = 24

# Confidence is recomputed from the evidence found, never taken from the model.
# The weights encode how much each basis is worth; a relationship with nothing
# behind it must not be able to report itself as a 0.9.
_CONFIDENCE_BY_BASIS = {
    RelationshipBasis.STATED: 0.9,
    RelationshipBasis.QUOTED: 0.7,
    RelationshipBasis.INFERRED: 0.2,
}

_THEME_PROMPT = """Given a set of research papers with their extracted insights, identify the major research themes that emerge across them.

Papers:
{papers_json}

For each theme, identify:
- A concise theme name
- A brief description
- Which papers belong to this theme (use the exact paper_id values listed above)
- Key concepts associated with this theme

Rules:
- Use ONLY the paper_id values that appear above. A theme naming any other
  paper is discarded.
- Every theme must include at least one paper_id.
- A theme supported by a single paper is only worth listing if that paper is the
  main work in that area; do not split one broad theme into a theme per paper.
- Derive names and descriptions from the listed papers only. Do not use outside
  knowledge of the field, and do not add papers that are not listed.

Return a JSON object with a single key "themes" whose value is an array of theme
objects. Return a bare array instead of wrapping it and the output cannot be read
reliably from this model family."""

_RELATIONSHIP_PROMPT = """Given a set of research papers with their extracted insights, identify meaningful relationships between pairs of papers.

Papers:
{papers_json}

For each pair of papers that have a relationship, identify:
- The source paper ID
- The target paper ID
- The relationship type (introduces, extends, improves, builds_on, compares_with, evaluates, addresses, alternative_to)
- Evidence: for each, the paper_id the claim is about and a SHORT verbatim span
  copied from that paper's listed fields above

Rules:
- Both papers must appear in the list above, and must be different papers.
- Every relationship needs at least one evidence entry naming one of its two
  papers. Copy the span exactly as written in that paper's fields; an evidence
  entry whose span is not present in the named paper is discarded, and a
  relationship left with no evidence is reported as unverified inference.
- For extends, improves, and builds_on, the source must be the EARLIER paper. A
  later paper cannot extend an earlier one; such an edge is discarded.
- Do not invent a relationship because two papers sound related. If no listed
  field supports a connection, do not report it.
- Do not use outside knowledge of the literature or of these papers.

Return a JSON object with a single key "relationships" whose value is an array of
relationship objects. Return a bare array instead of wrapping it and the output
cannot be read reliably from this model family."""


def _normalize(text: str) -> str:
    return " ".join((text or "").lower().split())


def _as_text(value: object) -> str:
    """Flatten an extracted field to text whether it is a string or a list.

    PaperInsight mixes both shapes (key_idea is a str, main_contribution is a
    list[str]), so anything assembling prose from these fields has to accept
    either. Doing it per-field is what kept a type change to one field from
    being caught until a live run.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, set)):
        return " ".join(_as_text(v) for v in value)
    return str(value)


def _paper_blob(insight: PaperInsight) -> str:
    """The paper's own extracted prose, as one searchable string.

    This is the only surface available here: the mapping stage receives
    insights, not document text, so a span can be checked against what was
    actually extracted from that paper. Anything unverifiable against this is
    treated as unverified rather than assumed.
    """
    parts = [
        insight.title,
        insight.key_idea,
        insight.method,
        insight.architecture,
        insight.main_contribution,
        insight.limitations,
        insight.assumptions,
        insight.future_work,
        insight.research_area,
        insight.related_concepts,
        # Spans the paper's own extraction already verified, so they are fair
        # game as evidence for a relationship about this paper.
        [e.quote or "" for e in insight.evidence],
    ]
    return _normalize(" ".join(p for p in (_as_text(part) for part in parts) if p))


def _year_of(insight: PaperInsight | None) -> int | None:
    if insight is None:
        return None
    year = insight.year
    if isinstance(year, int) and not isinstance(year, bool) and 1000 <= year <= 2999:
        return year
    return None


# Keys a model has used to wrap the array it was asked to return bare.
_ARRAY_WRAPPER_KEYS = (
    "items",
    "results",
    "themes",
    "relationships",
    "data",
    "rows",
    "values",
    "value",
    "output",
)

_THEME_ROW_KEYS = ("theme", "description", "papers", "concepts")
_RELATION_ROW_KEYS = ("source", "target", "relation", "evidence")


def _as_rows(raw: object, row_keys: tuple[str, ...]) -> list[dict]:
    """Coerce whatever the model returned into a list of row dicts.

    Both stages declare a top-level array schema, but that is a request, not a
    guarantee: on this chain ``gpt-oss-120b`` returns a bare object when the
    schema says array, and wraps the array in ``{"items": [...]}`` for other
    prompts. A validator that only accepts a list therefore throws away
    well-formed output, and because every call reports success the run ends up
    with analysed papers and no themes, no relationships, and no overview.
    """
    if isinstance(raw, list):
        return [row for row in raw if isinstance(row, dict)]
    if not isinstance(raw, dict):
        return []
    # A wrapper object: take the array it carries, empty or not.
    for key in _ARRAY_WRAPPER_KEYS:
        value = raw.get(key)
        if isinstance(value, list):
            return [row for row in value if isinstance(row, dict)]
    # Otherwise a single row that came back unwrapped.
    if any(key in raw for key in row_keys):
        return [raw]
    return []


def _first_str(row: dict, *keys: str) -> str:
    """First non-empty string among alias keys, trimmed.

    Aliases only recover a field the model plainly meant; every value still has
    to survive the same validation, so a rename cannot smuggle in a claim the
    original key would have rejected.
    """
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def validate_themes(
    raw: object,
    corpus_ids: set[str],
    max_themes: int | None = None,
) -> tuple[list[ResearchTheme], list[str]]:
    """Keep only themes grounded in real papers.

    A theme is a claim that a group of these papers shares a direction. Naming a
    paper that is not in the corpus makes it unfalsifiable, and a theme left with
    no papers is just a label -- so both are dropped rather than shown.

    ``max_themes`` caps the set a small corpus can support: a 5-paper quick
    landscape hasn't the sample for a full taxonomy, and padding it would read
    like a finding. The cap is recorded in ``problems``, never silent.
    """
    cap = MAX_THEMES if max_themes is None else max_themes
    problems: list[str] = []
    rows = _as_rows(raw, _THEME_ROW_KEYS)
    kept: list[ResearchTheme] = []
    seen: set[str] = set()
    for row in rows:
        name = _first_str(row, "theme", "name", "title")
        if not name:
            problems.append(
                f"dropped a theme with no name (keys returned: {sorted(row)})"
            )
            continue
        papers = [str(p).strip() for p in (row.get("papers") or []) if str(p).strip()]
        unknown = [p for p in papers if p not in corpus_ids]
        real = [p for p in papers if p in corpus_ids]
        if unknown:
            problems.append(
                f"theme {name!r} named {len(unknown)} paper(s) not in the corpus: "
                f"{', '.join(unknown[:4])}"
            )
        if not real:
            # Every paper it claimed was invented, so there is nothing left.
            problems.append(f"dropped theme {name!r}: no supporting paper in the corpus")
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        kept.append(
            ResearchTheme(
                theme=name,
                description=str(row.get("description", "") or "").strip(),
                # deduped, corpus order preserved so the UI is stable
                papers=list(dict.fromkeys(real)),
                concepts=[
                    str(c).strip()
                    for c in (row.get("concepts") or [])
                    if str(c).strip()
                ],
            )
        )
    if len(kept) > cap:
        problems.append(f"capped {len(kept)} themes at {cap}")
        kept = kept[:cap]
    return kept, problems


def validate_relationships(
    raw: object,
    insights: list[PaperInsight],
) -> tuple[list[Relationship], list[str]]:
    """Keep only relationships that survive a corpus, vocabulary, time, and
    evidence check.

    Every failure mode here produced a plausible-looking edge: a pair of papers
    that merely sound related, a "builds_on" pointing backwards in time, a
    confidence score the model invented. Each is dropped or recomputed, and the
    reason is recorded so the run can say what it discarded.
    """
    problems: list[str] = []
    by_id = {i.paper_id: i for i in insights}
    corpus_ids = set(by_id)
    blobs = {pid: _paper_blob(insight) for pid, insight in by_id.items()}

    rows = _as_rows(raw, _RELATION_ROW_KEYS)
    kept: list[Relationship] = []
    seen: set[tuple[str, str, str]] = set()
    for row in rows:
        source = _first_str(row, "source", "from", "src")
        target = _first_str(row, "target", "to", "dst")
        relation = _first_str(row, "relation", "type")
        label = f"{source}->{target}"

        if not source or not target:
            problems.append(f"dropped a relationship with an empty endpoint ({label})")
            continue
        if source == target:
            problems.append(f"dropped self-referential relationship on {source}")
            continue
        missing = [p for p in (source, target) if p not in corpus_ids]
        if missing:
            problems.append(
                f"dropped {label} {relation or '?'}: paper(s) not in the corpus: "
                f"{', '.join(missing)}"
            )
            continue
        if relation not in RELATION_TYPES:
            problems.append(
                f"dropped {label}: relation {relation!r} is not one of "
                f"{', '.join(RELATION_TYPES)}"
            )
            continue

        source_year = _year_of(by_id.get(source))
        target_year = _year_of(by_id.get(target))
        if (
            relation in _TIME_FORWARD
            and source_year is not None
            and target_year is not None
            and source_year > target_year
        ):
            problems.append(
                f"dropped {label} {relation}: source is {source_year}, target "
                f"{target_year}, so it cannot be an earlier work extending a later one"
            )
            continue

        evidence, basis = _ground_evidence(
            row.get("evidence"), (source, target), blobs, problems, label
        )
        if basis is RelationshipBasis.INFERRED and not _plausible_pair(
            by_id[source], by_id[target]
        ):
            # Nothing textual, and not even a shared area or concept: this is
            # the same guess the old all-pairs fallback made, one LLM hop away.
            problems.append(
                f"dropped {label} {relation}: no evidence and no shared concept"
            )
            continue

        key = (source, relation, target)
        if key in seen:
            continue
        seen.add(key)
        kept.append(
            Relationship(
                source=source,
                relation=relation,
                target=target,
                confidence=_CONFIDENCE_BY_BASIS[basis],
                evidence=evidence,
                basis=basis,
                source_year=source_year,
                target_year=target_year,
            )
        )
    if len(kept) > MAX_RELATIONSHIPS:
        problems.append(f"capped {len(kept)} relationships at {MAX_RELATIONSHIPS}")
        kept = kept[:MAX_RELATIONSHIPS]
    return kept, problems


def _plausible_pair(source: PaperInsight, target: PaperInsight) -> bool:
    """Whether two papers share a concrete label at all.

    The only bar an unevidenced edge has to clear: some overlap the extraction
    actually recorded, rather than the two merely being in the same run.
    """
    shared_areas = set(source.research_area) & set(target.research_area)
    if shared_areas:
        return True
    source_terms = {t.casefold() for t in source.related_concepts}
    target_terms = {t.casefold() for t in target.related_concepts}
    return bool(source_terms & target_terms)


def _ground_evidence(
    raw: object,
    endpoints: tuple[str, str],
    blobs: dict[str, str],
    problems: list[str],
    label: str,
) -> tuple[list[Evidence], RelationshipBasis]:
    """Keep only evidence spans that occur in a named paper's extracted text.

    A relationship between two papers is the easiest claim in this pipeline to
    invent -- the pair is always plausible and neither paper has to say so. So an
    evidence entry has to name one of the two papers AND carry a span found in
    that paper, otherwise it is discarded rather than displayed as support.
    """
    items = raw if isinstance(raw, list) else []
    kept: list[Evidence] = []
    stated = False
    for item in items:
        if not isinstance(item, dict):
            continue
        paper_id = str(item.get("paper_id", "") or "").strip()
        if paper_id not in endpoints:
            problems.append(
                f"{label}: dropped evidence naming {paper_id or '(none)'!r}, "
                f"which is not one of its two papers"
            )
            continue
        quote = str(item.get("quote", "") or "").strip()
        if not quote:
            continue
        if _normalize(quote) not in blobs.get(paper_id, ""):
            problems.append(
                f"{label}: dropped evidence span not found in {paper_id}"
            )
            continue
        kept.append(
            Evidence(
                claim=str(item.get("claim", "") or quote).strip() or quote,
                quote=quote,
                section=item.get("section") or None,
                page=item.get("page"),
                # The paper the span was verified against. Without this an
                # evidence item cannot be traced to who said it.
                source_paper_id=paper_id,
            )
        )
        if str(item.get("kind", "") or "").strip().casefold() == "explicit_reference":
            stated = True
    if not kept:
        return [], RelationshipBasis.INFERRED
    if stated:
        return kept, RelationshipBasis.STATED
    return kept, RelationshipBasis.QUOTED


def _record(problems: list[str] | None, message: str) -> None:
    if problems is not None:
        problems.append(message)


async def detect_themes(
    insights: list[PaperInsight],
    errors: list[str] | None = None,
    max_themes: int | None = None,
) -> list[ResearchTheme]:
    """Detect themes grounded in the given papers.

    Returns an empty list on LLM failure and records why. It used to fall back to
    grouping papers by `research_area`, which produced a taxonomy that looked
    like a finding while containing nothing that was not already in the input.
    """
    if not insights:
        return []
    router = get_router()

    papers_json = [
        {
            "paper_id": i.paper_id,
            "title": i.title,
            "year": i.year,
            "method": i.method,
            "research_area": i.research_area,
            "key_idea": i.key_idea,
            "paper_role": i.paper_role.value if i.paper_role else None,
            "related_concepts": i.related_concepts,
        }
        for i in insights
    ]

    try:
        result, _prov = await router.complete_json(
            # Single user message (persona merged in): gpt-oss-class
            # models are instructed to avoid system prompts on Groq.
            messages=[
                {
                    "role": "user",
                    "content": (
                        "You are an academic research analyst that identifies "
                        "research themes across papers.\n\n"
                        + _THEME_PROMPT.format(papers_json=json.dumps(papers_json, indent=2))
                    ),
                },
            ],
            response_schema={
                # A named array inside an object, never a bare top-level array.
                # Structured output is enforced reliably for objects and not at
                # all for a top-level array on this chain: gpt-oss-120b returned
                # a bare object and qwen returned {"": []}, so a bare array
                # schema produced output that was shaped nothing like the schema
                # and was then discarded. validate_themes still accepts the bare
                # array and the other wrapper keys as a safety net.
                "type": "object",
                "properties": {
                    "themes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "theme": {"type": "string"},
                                "description": {"type": "string"},
                                "papers": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "concepts": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                            "required": ["theme", "description", "papers", "concepts"],
                        },
                    }
                },
                "required": ["themes"],
            },
            # Named themes/relationships for 8 papers run ~4k+ tokens of JSON; a
            # hardcoded 4096 truncated the array mid-object and lost the stage,
            # so this follows the configured budget.
            max_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
            temperature=0.5,
            stage="themes",
        )
    except Exception as exc:  # noqa: BLE001
        # No fallback: an empty theme list with a recorded cause is honest,
        # where a resummarized input list was indistinguishable from a finding.
        _record(errors, f"themes: {type(exc).__name__}: {exc}")
        return []

    corpus_ids = {i.paper_id for i in insights}
    themes, problems = validate_themes(result, corpus_ids, max_themes=max_themes)
    for problem in problems:
        _record(errors, f"themes: {problem}")
    if not themes and not problems:
        _record(errors, "themes: model returned no usable themes")
    return themes


async def detect_relationships(
    insights: list[PaperInsight],
    errors: list[str] | None = None,
) -> list[Relationship]:
    """Detect relationships, each backed by a span from a real paper.

    Returns an empty list on LLM failure and records why. The previous
    all-pairs fallback emitted an "addresses" edge between any two papers that
    shared a research area, with no evidence and a confidence of 0.5 -- a
    fabricated lineage indistinguishable from a cited one.
    """
    if not insights:
        return []
    router = get_router()

    papers_json = [
        {
            "paper_id": i.paper_id,
            "title": i.title,
            "year": i.year,
            "method": i.method,
            "key_idea": i.key_idea,
            "main_contribution": i.main_contribution,
            "research_area": i.research_area,
            "related_concepts": i.related_concepts,
        }
        for i in insights
    ]

    try:
        result, _prov = await router.complete_json(
            # Single user message (persona merged in): gpt-oss-class
            # models are instructed to avoid system prompts on Groq.
            messages=[
                {
                    "role": "user",
                    "content": (
                        "You are an academic research analyst that identifies "
                        "relationships between papers.\n\n"
                        + _RELATIONSHIP_PROMPT.format(
                            papers_json=json.dumps(papers_json, indent=2)
                        )
                    ),
                },
            ],
            response_schema={
                # Named array inside an object, for the same reason as themes.
                "type": "object",
                "properties": {
                    "relationships": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "source": {"type": "string"},
                                "relation": {
                                    "type": "string",
                                    "enum": list(RELATION_TYPES),
                                },
                                "target": {"type": "string"},
                                "evidence": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "paper_id": {"type": "string"},
                                            "quote": {"type": "string"},
                                            "claim": {"type": "string"},
                                            "kind": {
                                                "type": "string",
                                                "enum": [
                                                    "explicit_reference",
                                                    "shared_topic",
                                                ],
                                            },
                                        },
                                        "required": ["paper_id", "quote"],
                                    },
                                },
                            },
                            "required": ["source", "relation", "target"],
                        },
                    }
                },
                "required": ["relationships"],
            },
            # Named themes/relationships for 8 papers run ~4k+ tokens of JSON; a
            # hardcoded 4096 truncated the array mid-object and lost the stage,
            # so this follows the configured budget.
            max_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
            temperature=0.5,
            stage="relationships",
        )
    except Exception as exc:  # noqa: BLE001
        _record(errors, f"relationships: {type(exc).__name__}: {exc}")
        return []

    relationships, problems = validate_relationships(result, insights)
    for problem in problems:
        _record(errors, f"relationships: {problem}")
    return relationships
