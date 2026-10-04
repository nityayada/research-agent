"""Structured overview claims: validation, deterministic rendering, and audit.

The overview used to be a single free-text LLM call whose only instruction was
"ground every claim in the dossier". Nothing checked the result, so a sentence
the papers supported and a sentence the model supplied from memory arrived in
the same voice, and a run over three papers produced confident statements about
"the field" with no way to tell which was which.

The change is to make the model emit claims instead of prose, hold each claim to
a bar that depends on what kind of claim it is, and assemble the visible text
ourselves. Two categories are withheld outright: ``background`` (context the
corpus does not establish) and ``speculation`` (projections), because those are
what a language model fills in from memory most readily.

What this does *not* do is verify meaning. A model can still write an unsupported
sentence and attach a valid anchor to it; the defense is that every claim must
carry at least one real span, that the rendering is ours, and that
:func:`audit_overview` re-checks the output. Entailment checking would need a
judge model, which is a different tradeoff.
"""

from __future__ import annotations

import logging
import re

from research_agent.models.schemas import (
    ClaimAnchor,
    ClaimCategory,
    ClaimUnit,
    CorpusContext,
    OverviewAudit,
    PaperInsight,
)

_log = logging.getLogger("research_agent.synthesis.claims")

# Fields a claim may anchor to. These are the extraction's own outputs, so an
# anchor names something that was actually read out of the paper rather than a
# part of it nobody looked at.
ANCHORABLE_FIELDS = (
    "title",
    "problem",
    "research_question",
    "key_idea",
    "method",
    "architecture",
    "main_contribution",
    "datasets",
    "baselines",
    "metrics",
    "results",
    "limitations",
    "assumptions",
    "future_work",
    "research_area",
    "related_concepts",
)

# Categories rendered when nothing else is asked for. BACKGROUND is off because
# the corpus cannot establish why an area matters; SPECULATION is off because a
# projection stated in the same voice as a finding reads as one.
DEFAULT_INCLUDED = (ClaimCategory.DIRECT_EVIDENCE, ClaimCategory.SYNTHESIS)

# Minimum distinct papers backing each category. A synthesis claim with one
# source is not a synthesis, it is a direct claim wearing the wrong label.
_MIN_PAPERS = {
    ClaimCategory.DIRECT_EVIDENCE: 1,
    ClaimCategory.SYNTHESIS: 2,
    # Nothing is required of these two, because they are not rendered by
    # default. If a caller opts in, they are held to the weaker bar of being
    # traceable to at least one paper.
    ClaimCategory.BACKGROUND: 1,
    ClaimCategory.SPECULATION: 1,
}

# Aspect -> the heading its claims are rendered under. An aspect with no entry
# still renders, under a generic label, rather than being dropped.
ASPECT_HEADINGS = {
    "problem": "The problem",
    "question": "Open questions",
    "method": "Methods",
    "architecture": "Architecture",
    "result": "Results",
    "trend": "Directions",
    "limitation": "Limitations",
    "consensus": "Where the papers agree",
    "disagreement": "Where they differ",
}

_ORDERED_ASPECTS = tuple(ASPECT_HEADINGS)

# Phrases that assert the sample is the field. A retrieved corpus is never
# exhaustive, so a rendered overview containing one of these is a defect in the
# renderer, not a claim to be softened.
COMPLETENESS_PATTERNS = (
    # "the field is fully mapped" and "has been fully mapped" are the same claim;
    # anchoring on the adverb alone keeps the phrasing from mattering.
    r"\bthe field (?:has|is|was|were)(?: been)? (?:entirely|fully|completely)\b",
    r"\ball (?:of the )?(?:papers|works|work|literature|research)\b",
    r"\bevery (?:paper|work|approach|method) (?:in|of) (?:the|this) field\b",
    r"\bcomprehensive (?:review|survey|overview)\b",
    r"\bexhaustive (?:review|survey|overview)\b",
    r"\bthe state of the art is\b",
    r"\bno (?:paper|work) (?:has|have) (?:ever )?(?:addressed|studied|proposed)\b",
    r"\bnobody (?:has|have)\b",
    r"\bthroughout the (?:entire )?field\b",
)

# A paper id leaking into prose is a formatting failure: the reader sees a
# dossier key, not a citation.
_ID_LEAK = re.compile(r"\b\d{4}\.\d{4,5}\b|\barxiv[:\s]", re.IGNORECASE)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _normalize(text: str) -> str:
    return " ".join((text or "").lower().split())


def _field_text(insight: PaperInsight, field: str) -> str:
    """The text of one extracted field, as a searchable string."""
    value = getattr(insight, field, None)
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, set)):
        return " ".join(str(v) for v in value if v)
    return str(value)


def _insight_blob(insight: PaperInsight) -> str:
    return _normalize(" ".join(_field_text(insight, f) for f in ANCHORABLE_FIELDS))


def validate_claims(
    raw: object,
    insights: list[PaperInsight],
    corpus: CorpusContext | None = None,
    included: tuple[ClaimCategory, ...] = DEFAULT_INCLUDED,
) -> tuple[list[ClaimUnit], list[ClaimUnit], OverviewAudit]:
    """Split model output into (kept, dropped, audit).

    A claim is kept only if its anchors resolve to real papers and real fields,
    and, where the category demands it, enough distinct papers back it. Anything
    else is dropped rather than rendered -- the point is that the visible prose
    cannot contain a claim that failed a check.

    Every dropped claim is returned with its ``dropped_reason`` set, so a caller
    can say which claim was lost and why instead of only how many. The audit
    keeps the numeric split between the two reasons for losing one: ``rejected``
    means it failed a check, ``suppressed`` means it was well-formed but is not
    part of the default narrative.
    """
    by_id = {i.paper_id: i for i in insights}

    # The documented response is the envelope ``{"claims": [...]}``; a bare list
    # is also accepted so callers can hand over already-unwrapped rows. Anything
    # else is a contract violation below, NOT an empty claim set.
    rows = raw.get("claims") if isinstance(raw, dict) else raw
    rows = rows if isinstance(rows, list) else []

    # A dict response is the documented shape. If it has no ``claims`` list the
    # model ignored the schema (typically returning the old ``{"overview": str}``)
    # and every claim is lost. That must be reported as a contract violation,
    # not silently read as "the model had nothing to say": otherwise the run
    # renders a bare scope line and still reports the overview as complete.
    if isinstance(raw, dict) and not isinstance(raw.get("claims"), list):
        _log.warning(
            "overview response had no 'claims' list (keys=%s); treating as a contract violation",
            sorted(str(k) for k in raw)[:6],
        )
        return (
            [],
            [
                ClaimUnit(
                    claim="",
                    category=ClaimCategory.DIRECT_EVIDENCE,
                    dropped_reason=(
                        "model response is missing a 'claims' list "
                        f"(keys: {sorted(str(k) for k in raw)[:6]})"
                    ),
                )
            ],
            OverviewAudit(rejected=1),
        )

    kept: list[ClaimUnit] = []
    dropped: list[ClaimUnit] = []
    audit = OverviewAudit()
    supports_synthesis = corpus.supports_synthesis() if corpus is not None else len(by_id) > 1

    def _unusable(text: str) -> ClaimUnit | None:
        """A row too malformed to even name a category, recorded as a rejection."""
        audit.rejected += 1
        if not text:
            return None
        return ClaimUnit(
            claim=text,
            category=ClaimCategory.DIRECT_EVIDENCE,
            dropped_reason="claim is malformed and names no usable category",
        )

    for row in rows:
        if not isinstance(row, dict):
            unusable = _unusable("")
            if unusable:
                dropped.append(unusable)
            continue
        text = str(row.get("claim", "") or "").strip()
        if not text:
            unusable = _unusable("")
            if unusable:
                dropped.append(unusable)
            continue
        try:
            category = ClaimCategory(str(row.get("category", "") or "").strip())
        except ValueError:
            unusable = _unusable(text)
            if unusable:
                dropped.append(unusable)
            continue

        claim = ClaimUnit(
            claim=text,
            category=category,
            aspect=(str(row.get("aspect", "") or "").strip() or None),
        )

        if category is ClaimCategory.SYNTHESIS and not supports_synthesis:
            # One paper cannot corroborate anything. Refused outright rather
            # than quietly relabelled, because the model's choice of category is
            # information about what it thought it was asserting.
            claim.dropped_reason = (
                "synthesis claim refused: the corpus has a single source"
            )
            dropped.append(claim)
            audit.suppressed += 1
            continue

        resolved, problems = _resolve_anchors(row.get("anchors"), by_id)
        claim.anchors = resolved
        if problems:
            claim.dropped_reason = "; ".join(problems)
            dropped.append(claim)
            audit.rejected += 1
            continue

        needed = _MIN_PAPERS[category]
        distinct = len(claim.paper_ids())
        if distinct < needed:
            claim.dropped_reason = (
                f"{category.value} claim needs {needed} distinct paper(s), "
                f"has {distinct}"
            )
            if category in included:
                dropped.append(claim)
                audit.rejected += 1
            else:
                dropped.append(claim)
                audit.suppressed += 1
            continue

        if category not in included:
            claim.dropped_reason = f"{category.value} claims are not included"
            dropped.append(claim)
            audit.suppressed += 1
            continue

        kept.append(claim)

    if not kept:
        _log.info("no overview claims survived validation (rejected=%d)", audit.rejected)
    return kept, dropped, audit


def _resolve_anchors(
    raw: object, by_id: dict[str, PaperInsight]
) -> tuple[list[ClaimAnchor], list[str]]:
    """Keep only anchors that name a real paper, a real field, and a real span."""
    items = raw if isinstance(raw, list) else []
    resolved: list[ClaimAnchor] = []
    problems: list[str] = []
    if not items:
        return [], ["claim has no anchors"]
    for item in items:
        if not isinstance(item, dict):
            problems.append("malformed anchor")
            continue
        paper_id = str(item.get("paper_id", "") or "").strip()
        field = str(item.get("field", "") or "").strip()
        quote = str(item.get("quote", "") or "").strip() or None
        if paper_id not in by_id:
            problems.append(f"anchor names {paper_id or '(none)'!r}, not in the corpus")
            continue
        if field not in ANCHORABLE_FIELDS:
            problems.append(f"anchor field {field!r} is not an extracted field")
            continue
        if not _field_text(by_id[paper_id], field):
            problems.append(f"anchor field {field!r} is empty in {paper_id}")
            continue
        if quote and _normalize(quote) not in _insight_blob(by_id[paper_id]):
            problems.append(f"anchor span not found in {paper_id}.{field}")
            continue
        resolved.append(ClaimAnchor(paper_id=paper_id, field=field, quote=quote))
    return resolved, problems


def _citation_suffix(claim: ClaimUnit, by_id: dict[str, PaperInsight]) -> str:
    """A short, human-readable attribution built from the claim's own anchors.

    Rendered from validated anchors rather than anything the model wrote, so the
    attribution cannot disagree with the evidence that earned the claim its
    place in the text.
    """
    parts: list[str] = []
    for anchor in claim.anchors:
        insight = by_id.get(anchor.paper_id)
        if insight is None:
            continue
        label = insight.title.strip() or anchor.paper_id
        # Long titles crowd the prose; the reader can hover the paper list.
        if len(label) > 48:
            label = label[:47].rstrip() + "…"
        year = insight.year
        parts.append(f"{label} ({year})" if year else label)
    # Preserve order, drop repeats: two anchors on one paper is one citation.
    unique = list(dict.fromkeys(parts))
    if not unique:
        return ""
    if len(unique) == 1:
        return f" [{unique[0]}]"
    return " [" + "; ".join(unique[:-1]) + f"; {unique[-1]}]"


def overview_lead(corpus: CorpusContext | None = None) -> str:
    """The fixed opening line stating what the overview is based on.

    It is this module's own text, not the model's, and it is deliberately
    hedged ("not an exhaustive survey"). Callers pass it to audit_overview as
    vetted text so those hedges are not mistaken for the overclaims the audit
    exists to catch.
    """
    scope = corpus.scope_statement() if corpus is not None else ""
    return scope or "Based on the papers analyzed in this run."


def render_overview(
    claims: list[ClaimUnit],
    insights: list[PaperInsight],
    corpus: CorpusContext | None = None,
) -> str:
    """Assemble the overview text from validated claims. No model involved.

    Deterministic on purpose: the prose is a function of the claims that passed
    validation, so there is no path by which a sentence the model produced
    reaches the reader without an anchor behind it.
    """
    if not claims:
        return ""
    by_id = {i.paper_id: i for i in insights}

    lead = overview_lead(corpus)

    grouped: dict[str, list[ClaimUnit]] = {}
    for claim in claims:
        aspect = (claim.aspect or "").strip().casefold()
        grouped.setdefault(aspect, []).append(claim)

    ordered = [a for a in _ORDERED_ASPECTS if grouped.get(a)]
    ordered += sorted(a for a in grouped if a not in _ORDERED_ASPECTS)

    blocks = [lead]
    for aspect in ordered:
        heading = ASPECT_HEADINGS.get(aspect, aspect.replace("_", " ").capitalize() or "Notes")
        sentences: list[str] = []
        for claim in grouped[aspect]:
            text = _tidy(claim.claim)
            if not text:
                continue
            sentences.append(f"{text}{_citation_suffix(claim, by_id)}")
        if sentences:
            blocks.append(f"{heading}. {' '.join(sentences)}")

    return "\n\n".join(blocks)


def _tidy(text: str) -> str:
    """One claim, one sentence, with the model's own framing removed.

    A trailing period is added rather than trusted: without it two adjacent
    claims run together, and with a doubled one the text reads as a typo. The
    first character is uppercased for the same reason.
    """
    body = " ".join((text or "").split()).strip()
    if not body:
        return ""
    # The renderer adds the sentence break, so a model-supplied one at the end
    # would double up; an internal one is left alone.
    body = body.rstrip(" .;")
    if not body:
        return ""
    return body[0].upper() + body[1:] + "."


def audit_overview(
    text: str,
    audit: OverviewAudit | None = None,
    vetted: str = "",
) -> OverviewAudit:
    """Re-check rendered prose against rules the renderer is supposed to hold.

    The renderer cannot produce a completeness claim or leak a dossier key, so a
    violation here means the renderer changed. It is reported rather than raised
    because the overview is optional and must never fail a run.

    ``vetted`` is this module's own text (the scope lead). The scans below look
    for the model overclaiming the field, and the lead's hedges read exactly
    like that overclaim when matched literally ("not an exhaustive survey"), so
    it is excluded from them. Emptiness is still judged on the whole text.
    """
    result = audit.model_copy() if audit is not None else OverviewAudit()
    body = (text or "").replace(vetted, "") if vetted else (text or "")
    for pattern in COMPLETENESS_PATTERNS:
        match = re.search(pattern, body, re.IGNORECASE)
        if match:
            result.ok = False
            result.violations.append(
                f"completeness claim in rendered overview: {match.group(0)!r}"
            )
    leak = _ID_LEAK.search(body)
    if leak:
        result.ok = False
        result.violations.append(f"paper id leaked into prose: {leak.group(0)!r}")
    if not body.strip():
        result.ok = False
        result.violations.append("rendered overview is empty")
    return result


def count_sentences(text: str) -> int:
    return len([s for s in _SENTENCE_END.split(text or "") if s.strip()])
