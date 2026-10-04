"""Reader-facing topic overview synthesized from the selected papers.

The landscape's templated ``overview`` line only states stats (N papers,
year span, M themes). This module turns the same inputs into a short
plain-text narrative about the *topic itself* so a user can understand
the field before diving into papers.

Fully optional: any failure degrades cleanly to ``None`` and the caller
keeps the templated line. The run is never blocked or marked degraded
because of an unavailable overview.
"""

from __future__ import annotations

import logging

from research_agent.config.settings import settings
from research_agent.llm.router import get_router
from research_agent.models.schemas import (
    ClaimCategory,
    CorpusContext,
    PaperAnalysisStatus,
    PaperInsight,
    ReadingStep,
    Relationship,
    ResearchTheme,
)
from research_agent.synthesis.claims import (
    audit_overview,
    overview_lead,
    render_overview,
    validate_claims,
)

_log = logging.getLogger(__name__)

_FIELD_MAX = 350
_THEME_DESC_MAX = 160
_MILESTONE_MAX = 160
_MAX_RELATIONSHIPS = 8
# Claims for 8 papers (each with a verbatim quote) run well past 700 tokens,
# so the response truncated mid-object and the whole overview was lost.
# Follows the configured budget like the other structured stages.
_MAX_OUTPUT_TOKENS = settings.LLM_MAX_OUTPUT_TOKENS

# The fields the dossier prints per paper. Kept explicit and in the extraction's
# own vocabulary so a model-written anchor has something exact to name, and so
# the dossier does not quietly grow fields the validator would then reject.
_DOSSIER_FIELDS = (
    "problem",
    "research_question",
    "key_idea",
    "method",
    "architecture",
    "main_contribution",
    "results",
    "limitations",
    "assumptions",
    "future_work",
)


def _as_text(value: object) -> str:
    """Flatten an extracted field to text for the dossier."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, set)):
        return "; ".join(str(v) for v in value if v)
    return str(value)

_PROMPT = """You are a research analyst summarizing {n} papers on "{topic}". The dossier below is the complete set of material you may use.

Return a JSON object with a single key "claims" whose value is an array of claim
objects. Each claim is ONE statement, written as a single sentence, with:

- "claim": the statement, in plain prose. No markdown, no citations, no URLs, no
  paper ids, no numbering. Do not refer to "the papers" or "the field" as a
  whole; say what the work does.
- "category": one of
    direct_evidence - a statement traceable to one paper's own text.
    synthesis     - a statement that holds only because two or more papers
                    agree or differ. Needs at least two anchors.
    background    - context the dossier does NOT establish (why the area
                    matters, history, market). These are discarded by default,
                    so do not spend effort here.
    speculation   - a projection about future work. Also discarded by default.
- "aspect": one of problem, question, method, architecture, result, trend,
  limitation, consensus, disagreement.
- "anchors": the evidence for this claim. Each anchor is an object with
    "paper_id"  - exactly as printed in the dossier.
    "field"     - the field the span came from, exactly as printed in the
                  dossier's PAPERS block (for example "key_idea", "method",
                  "limitations", "results").
    "quote"     - a SHORT span copied verbatim from that field.

Rules, and they are enforced:
- A claim with no anchor is discarded. Every claim needs at least one.
- An anchor whose paper_id is not in the dossier, whose field is not listed,
  or whose quote is not present verbatim in that field is discarded.
- Never assert something the dossier does not contain. You are summarizing
  these papers, not describing the field from your own knowledge. If the
  dossier does not say it, do not claim it.
- Do not write that these papers exhaust or represent the field. They are a
  sample, and the renderer will state the sample size.
- Relationships marked "NO EVIDENCE, inferred only" are unverified guesses.
  Do not turn one into a statement of fact.
- Prefer 6 to 12 claims. Fewer, well-anchored claims beat more vague ones.

DOSSIER
{dossier}"""

_SYSTEM = (
    "You are an academic research analyst. You return only JSON matching the requested schema."
)


def _clip(text: str, max_len: int) -> str:
    text = (text or "").strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"


_USABLE_FIELDS = ("problem", "research_question", "key_idea", "method", "architecture")


def _substantive_insights(insights: list[PaperInsight]) -> list[PaperInsight]:
    """Insights backed by a completed full-text analysis.

    Failed and abstract-only records are honest placeholders. They must not
    stand in for real reading when synthesizing a narrative about a field.
    """
    usable = []
    for insight in insights:
        status = getattr(insight, "status", None)
        status_value = status.value if hasattr(status, "value") else status
        if status_value != PaperAnalysisStatus.ANALYSIS_COMPLETE.value:
            continue
        if getattr(insight, "source_scope", "full_text") != "full_text":
            continue
        if all((getattr(insight, f, "") or "").strip() for f in _USABLE_FIELDS):
            usable.append(insight)
    return usable


def _build_dossier(
    topic: str,
    insights: list[PaperInsight],
    themes: list[ResearchTheme],
    relationships: list[Relationship],
    timeline: list[dict],
    reading_path: list[ReadingStep],
) -> str:
    papers = []
    for i in insights:
        # Field names are printed exactly as the extraction names them, because
        # a claim anchor is validated against those names. The dossier used to
        # say "key idea" where the field is `key_idea`, so every anchor the
        # model wrote from it was discarded for naming a field that did not
        # exist.
        stamp = f" ({i.year if i.year is not None else 'undated'}"
        stamp += f", {i.paper_role.value})" if i.paper_role else ")"
        lines = [
            f"- paper_id: {i.paper_id}",
            f"  title: {_clip(i.title, 200)}{stamp}",
        ]
        for field in _DOSSIER_FIELDS:
            value = _clip(_as_text(getattr(i, field, "")), _FIELD_MAX)
            if value:
                lines.append(f"  {field}: {value}")
        if i.research_area:
            lines.append(f"  research_area: {', '.join(i.research_area[:6])}")
        if i.related_concepts:
            lines.append(f"  related_concepts: {', '.join(i.related_concepts[:10])}")
        papers.append("\n".join(lines))
    paper_block = "\n".join(papers) or "(no papers)"

    theme_lines = []
    for t in themes:
        concepts = ", ".join(t.concepts[:8])
        concepts = f" concepts: {concepts}" if concepts else ""
        theme_lines.append(
            f"- {t.theme}: {_clip(t.description, _THEME_DESC_MAX)} ({len(t.papers)} papers{concepts})"
        )
    theme_block = "\n".join(theme_lines) or "(no themes)"

    timeline_lines = []
    for e in timeline[:12]:
        year = e.get("year")
        title = e.get("title", "")
        milestone = e.get("milestone", "")
        timeline_lines.append(
            f"- {year if year is not None else '?'} — {_clip(title, 200)}: {_clip(milestone, _MILESTONE_MAX)}"
        )
    timeline_block = "\n".join(timeline_lines) or "(no timeline)"

    rel_lines = []
    for r in relationships[: _MAX_RELATIONSHIPS]:
        # The basis travels with the edge on purpose. Reporting only an evidence
        # count made a quoted span and a bare inference look alike to the writer,
        # which is how an unevidenced guess ends up narrated as established
        # history. Years are included so "extends" can be read as a lineage.
        years = f" ({r.source_year}->{r.target_year})" if r.source_year and r.target_year else ""
        support = (
            f"{len(r.evidence)} span(s) in {r.basis.value}"
            if r.evidence
            else f"NO EVIDENCE, {r.basis.value} only"
        )
        rel_lines.append(f"- {r.source} —{r.relation}→ {r.target}{years}: {support}")
    rel_block = "\n".join(rel_lines) or "(no relationships)"

    path_block = "(no reading path)"
    if reading_path:
        first = reading_path[0]
        path_block = (
            f"- start with '{first.title}': {_clip(first.reason_to_read, _MILESTONE_MAX)}"
        )

    return (
        f"TOPIC: {topic}\n\n"
        f"PAPERS\n{paper_block}\n\n"
        f"THEMES\n{theme_block}\n\n"
        f"TIMELINE\n{timeline_block}\n\n"
        f"RELATIONSHIPS\n{rel_block}\n\n"
        f"READING PATH\n{path_block}"
    )


_CLAIM_SCHEMA: dict = {
    # The documented response is the envelope {"claims": [...]}, and
    # validate_claims reads it that way, but the schema used to declare a bare
    # top-level array -- which these models do not honour. The mismatch is why
    # a run could report "model response is missing a 'claims' list (keys: [])":
    # the model complied with the schema it was actually given. Objects are
    # enforced; top-level arrays are not. validate_claims still accepts a bare
    # list, so callers are unaffected either way.
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": [c.value for c in ClaimCategory],
                    },
                    "aspect": {"type": "string"},
                    "anchors": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "paper_id": {"type": "string"},
                                "field": {"type": "string"},
                                "quote": {"type": "string"},
                            },
                            "required": ["paper_id", "field"],
                        },
                    },
                },
                "required": ["claim", "category", "anchors"],
            },
        }
    },
    "required": ["claims"],
}


async def generate_topic_overview(
    topic: str,
    insights: list[PaperInsight],
    themes: list[ResearchTheme],
    relationships: list[Relationship],
    timeline: list[dict],
    reading_path: list[ReadingStep],
    corpus: CorpusContext | None = None,
    errors: list[str] | None = None,
) -> str | None:
    """Return an overview assembled from validated claims, or ``None``.

    The model contributes claims; it does not contribute prose. Each claim has to
    name real papers and real extracted fields before it is rendered, and the
    sentences are assembled here, so there is no path from model output to the
    reader that skips a check.

    Never raises: any LLM failure (quota, network, parse) degrades to the
    caller's deterministic fallback, keeping the run complete.
    """
    # `if not insights` passed for a run that produced only abstract-level
    # placeholders, so the model was handed a dossier of titles and snippets
    # and wrote a confident field overview on top of it. Require at least one
    # substantive full-text analysis before claiming to know the field, and use
    # only those papers as evidence — a failed record must not back a claim.
    usable = _substantive_insights(insights)
    if not usable:
        return None
    try:
        dossier = _build_dossier(topic, usable, themes, relationships, timeline, reading_path)
        client = get_router()
        result, _provenance = await client.complete_json(
            messages=[
                {"role": "system", "content": _SYSTEM},
                {
                    "role": "user",
                    "content": _PROMPT.format(topic=topic, n=len(usable), dossier=dossier),
                },
            ],
            response_schema=_CLAIM_SCHEMA,
            max_tokens=_MAX_OUTPUT_TOKENS,
            temperature=0.3,
            stage="overview",
        )
    except Exception as exc:  # noqa: BLE001
        _log.warning("topic overview unavailable for %r: %s", topic, exc)
        if errors is not None:
            errors.append(f"overview: {type(exc).__name__}: {exc}")
        return None

    kept, dropped, audit = validate_claims(result, usable, corpus)
    # Each dropped claim carries its own reason, so a thin overview can be
    # explained claim by claim instead of reported only as a low count.
    for claim in dropped:
        if errors is not None and claim.dropped_reason:
            errors.append(
                f"overview: dropped {claim.category.value} claim "
                f"{claim.claim[:60]!r}: {claim.dropped_reason}"
            )
    if errors is not None and not dropped and audit.rejected:
        errors.append(f"overview: discarded {audit.rejected} malformed claim(s)")

    text = render_overview(kept, usable, corpus)
    # The scope lead is ours and deliberately hedged, so it is excluded from the
    # overclaim scan while the emptiness check still covers the whole text.
    audit = audit_overview(text, audit, vetted=overview_lead(corpus))
    audit.rendered = len(kept)
    if not audit.ok:
        # The renderer is deterministic, so this means a renderer bug rather
        # than a bad model response. Recorded, not raised: the overview is
        # optional and must never fail a run.
        _log.warning("rendered overview failed its own audit: %s", audit.violations)
        if errors is not None:
            errors.extend(f"overview: {v}" for v in audit.violations)
        return None
    if not text.strip():
        if errors is not None:
            errors.append("overview: no claim survived validation")
        return None
    return text