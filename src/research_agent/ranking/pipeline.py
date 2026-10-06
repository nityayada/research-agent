from __future__ import annotations

import math

from research_agent.config.settings import settings
from research_agent.models.schemas import (
    CorpusContext,
    CorpusPaper,
    CorpusTier,
    LandscapeMode,
    PaperAnalysisStatus,
    PaperInsight,
    PaperMetadata,
    PaperRole,
    SelectionReason,
    SelectionSignals,
)
from research_agent.ranking.relevance import normalize_relevance


def _citation_normalized(papers: list[PaperMetadata]) -> dict[str, float]:
    """log1p-scaled, max-normalized citation signal (0 when no data)."""
    counts = [p.citation_count for p in papers if p.citation_count is not None]
    if not counts:
        return {}
    peak = max(counts)
    if peak <= 0:
        return {}
    return {
        p.paper_id: math.log1p(p.citation_count or 0) / math.log1p(peak)
        for p in papers
        if p.citation_count is not None
    }


def combine_scores(
    papers: list[PaperMetadata],
    bm25_weight: float | None = None,
    semantic_weight: float | None = None,
    citation_weight: float | None = None,
) -> list[PaperMetadata]:
    if bm25_weight is None:
        bm25_weight = settings.BM25_WEIGHT
    if semantic_weight is None:
        semantic_weight = settings.SEMANTIC_WEIGHT
    if citation_weight is None:
        citation_weight = settings.CITATION_WEIGHT

    citation_norm = _citation_normalized(papers)

    for paper in papers:
        bm25 = paper.bm25_score if paper.bm25_score is not None else 0.0
        semantic = paper.semantic_score if paper.semantic_score is not None else 0.0
        citation = citation_norm.get(paper.paper_id, 0.0)
        paper.combined_score = float(
            bm25 * bm25_weight + semantic * semantic_weight + citation * citation_weight
        )

    papers.sort(
        key=lambda p: p.combined_score if p.combined_score is not None else 0.0, reverse=True
    )
    return papers


def diversity_select(
    papers: list[PaperMetadata],
    n: int | None = None,
    reasons: dict[str, str] | None = None,
) -> list[PaperMetadata]:
    """Theme-anchored diversity selection.

    When `reasons` is given (a caller-owned dict) it records how each selected
    paper got its slot: "diversity" (won through the theme gate), "rank_fill"
    (chosen early while the set still had room), or "top_up" (added to reach n).
    These labels ground selection_reason — they come from the actual selection
    pass, not from the LLM.
    """
    if n is None:
        # Field default only. Paper-mode runs pass an explicit 1, so this never
        # silently widens a single-paper selection.
        n = settings.FINAL_PAPER_COUNT

    if len(papers) <= n:
        if reasons is not None:
            for paper in papers:
                reasons[paper.paper_id] = "rank_fill"
        return papers

    selected: list[PaperMetadata] = []
    candidates = list(papers)

    role_priority = {
        PaperRole.FOUNDATIONAL: 0,
        PaperRole.CORE_METHOD: 1,
        PaperRole.MAJOR_IMPROVEMENT: 2,
        PaperRole.SURVEY: 3,
        PaperRole.EVALUATION: 4,
        PaperRole.APPLICATION: 5,
        PaperRole.RECENT_DIRECTION: 6,
    }

    candidates.sort(key=lambda p: role_priority.get(p.llm_role, 99))

    selected_themes: set[str] = set()

    for paper in candidates:
        if len(selected) >= n:
            break

        paper_theme = _infer_theme(paper)
        theme_is_new = paper_theme not in selected_themes
        fill_headroom = len(selected) < n // 2

        if theme_is_new or fill_headroom:
            selected.append(paper)
            selected_themes.add(paper_theme)
            if reasons is not None:
                reasons[paper.paper_id] = "diversity" if theme_is_new and not fill_headroom else "rank_fill"

    # Theme-diversity gating can under-fill when many papers share one theme
    # (e.g. the whole parse pool is cs.CL). Top up with the remaining candidates
    # in ranked order so the final count is reached reliably.
    if len(selected) < n:
        for paper in papers:
            if len(selected) >= n:
                break
            if paper not in selected:
                selected.append(paper)
                if reasons is not None:
                    reasons[paper.paper_id] = "top_up"

    return selected[:n]


def _infer_theme(paper: PaperMetadata) -> str:
    if paper.categories:
        return paper.categories[0]
    if paper.llm_role == PaperRole.FOUNDATIONAL:
        return "foundational"
    if paper.llm_role == PaperRole.CORE_METHOD:
        return "core_method"
    if paper.llm_role == PaperRole.MAJOR_IMPROVEMENT:
        return "improvement"
    if paper.llm_role == PaperRole.SURVEY:
        return "survey"
    if paper.llm_role == PaperRole.EVALUATION:
        return "evaluation"
    if paper.llm_role == PaperRole.APPLICATION:
        return "application"
    return "recent_direction"


REQUIRED_INSIGHT_FIELDS = ("problem", "research_question", "key_idea", "method", "architecture")


def is_usable_insight(insight: object) -> bool:
    """True only for genuinely complete full-text analyses.

    Failed and abstract-only records are honest placeholders, never occupants
    of a final slot when a complete insight exists. Defined once because
    selection, corpus accounting, and the canonical backfill all have to agree:
    a paper counted as unusable by one and usable by another shows up as a
    corpus size that does not match the papers on screen.
    """
    status = getattr(insight, "status", None)
    status_value = status.value if isinstance(status, PaperAnalysisStatus) else status
    if status_value != PaperAnalysisStatus.ANALYSIS_COMPLETE.value:
        return False
    if getattr(insight, "source_scope", "full_text") != "full_text":
        return False
    return all(
        bool(getattr(insight, field, "")) for field in REQUIRED_INSIGHT_FIELDS
    )


def resolve_corpus_limits(
    run_mode: str | None, profile: str | None = None
) -> tuple[int, int]:
    """(parse_pool_size, final_count) for a run mode and corpus profile.

    One resolver, because the two numbers are not independent. The pool is a
    superset that exists so PDF/OCR/extraction failures cannot shrink the result
    below the requested final count -- so a final count at or above the pool
    makes the cap a silent no-op, returning however many happened to survive
    while reporting a number the run never reached. ``profile`` (quick/standard)
    is resolved once in the API and carried in state; without it the process
    default applies. Paper mode needs no profile: the query named one paper.
    """
    if run_mode == "paper":
        return settings.PAPER_PARSE_POOL_COUNT, settings.PAPER_FINAL_PAPER_COUNT
    resolved = settings.CORPUS_PROFILE if profile is None else profile
    if resolved == "quick":
        return settings.QUICK_PARSE_POOL_COUNT, settings.QUICK_FINAL_PAPER_COUNT
    return settings.PARSE_POOL_COUNT, settings.FINAL_PAPER_COUNT


def resolve_max_themes(run_mode: str | None, profile: str | None = None) -> int:
    """Theme cap for a run, so a smaller corpus doesn't get a padded taxonomy.

    A quick landscape (5 papers) reports ~3 themes; a standard one (8) can
    support the full MAX_THEMES. Fewer themes with a recorded drop reason is
    honest -- a 5-paper corpus forced into 8 themes is restated filler.
    """
    if run_mode == "paper":
        return 0
    _, final_count = resolve_corpus_limits(run_mode, profile)
    return 3 if final_count <= 5 else 8


def corpus_tier(corpus_size: int) -> CorpusTier:
    """Classify a corpus by how much it can actually support.

    Thresholds are set by what the narrative rules need, not by taste: with one
    paper nothing can be corroborated, and below four there are too few to
    compare several at once without over-reading the sample.
    """
    if corpus_size <= 1:
        return CorpusTier.SOLE_SOURCE
    if corpus_size <= 3:
        return CorpusTier.THIN
    return CorpusTier.SYNTHESIZABLE


def build_corpus_context(
    run_mode: str | None,
    papers: list[PaperMetadata],
    insights: list[PaperInsight],
    parse_pool_size: int | None = None,
) -> CorpusContext:
    """Describe the final corpus once, for every downstream stage to read.

    Built from papers that actually produced a usable insight, so corpus_size
    is the honest count and the tier reflects real coverage rather than the
    number the run set out to fill.
    """
    pool_size, final_target = resolve_corpus_limits(run_mode)
    usable = {i.paper_id for i in insights if is_usable_insight(i)}
    included = [p for p in papers if p.paper_id in usable]
    # Insights carry the fields papers sometimes lack (extracted year/area).
    insights_by_id = {i.paper_id: i for i in insights}

    corpus_papers: list[CorpusPaper] = []
    areas: list[str] = []
    for paper in included:
        insight = insights_by_id.get(paper.paper_id)
        year = _coerce_year(insight.year if insight else None) or _coerce_year(
            paper.published_date
        )
        area = list(insight.research_area) if insight and insight.research_area else []
        for name in area:
            if name not in areas:
                areas.append(name)
        corpus_papers.append(
            CorpusPaper(
                paper_id=paper.paper_id,
                title=paper.title or paper.paper_id,
                published_date=paper.published_date,
                year=year,
                research_area=area,
                is_canonical=paper.is_canonical,
            )
        )

    mode = (
        LandscapeMode.SINGLE_PAPER
        if run_mode == "paper"
        else LandscapeMode.TOPIC
    )
    return CorpusContext(
        mode=mode,
        tier=corpus_tier(len(corpus_papers)),
        parse_pool_size=parse_pool_size if parse_pool_size is not None else pool_size,
        final_target=final_target,
        corpus_size=len(corpus_papers),
        papers=corpus_papers,
        covered_areas=areas,
    )


def _coerce_year(value: object) -> int | None:
    """Best-effort four-digit year from an int or a date string."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 1000 <= value <= 2999 else None
    if isinstance(value, str):
        for token in value.replace("-", " ").split():
            if len(token) == 4 and token.isdigit():
                year = int(token)
                if 1000 <= year <= 2999:
                    return year
    return None


def select_final_papers(
    insights: list[PaperInsight],
    papers_by_id: dict[str, PaperMetadata],
    final_count: int | None = None,
    diversity_reasons: dict[str, str] | None = None,
) -> tuple[list[PaperMetadata], list[PaperInsight]]:
    """Pick the best ``final_count`` papers from those that produced insights.

    Papers are ranked by insight completeness first (all five required fields
    present), then relevance, so rate-limited or truncated extractions never
    occupy a final slot when complete insights are available. Selected papers
    go through diversity-aware selection; ``(papers, insights)`` are returned
    aligned so downstream stages only see the final set. ``diversity_reasons``,
    when given, is filled with how each paper won its slot (see
    ``diversity_select``) so callers can ground ``selection_reason``.
    """
    if final_count is None:
        final_count = settings.FINAL_PAPER_COUNT

    by_id = {i.paper_id: i for i in insights}

    def _rank(insight: PaperInsight) -> tuple:
        # Same three tests, in the same order, as is_usable_insight -- a paper
        # this considers placeholders must not outrank a complete extraction.
        status = insight.status
        status_value = status.value if isinstance(status, PaperAnalysisStatus) else status
        failed = status_value != PaperAnalysisStatus.ANALYSIS_COMPLETE.value
        abstract = (insight.source_scope or "full_text") != "full_text"
        incomplete = not all(
            bool(getattr(insight, field, "")) for field in REQUIRED_INSIGHT_FIELDS
        )
        return (failed, abstract, incomplete)

    pairs: list[tuple[tuple[bool, bool, bool], PaperInsight, PaperMetadata]] = []
    for insight in insights:
        paper = papers_by_id.get(insight.paper_id)
        if paper is None:
            continue
        pairs.append((_rank(insight), insight, paper))

    pairs.sort(
        key=lambda t: (
            t[0],
            -(t[2].combined_score if t[2].combined_score is not None else 0.0),
            -(t[2].llm_relevance if t[2].llm_relevance is not None else 0.0),
        ),
    )

    reasons = diversity_reasons if diversity_reasons is not None else {}
    selected = diversity_select([p for _, _, p in pairs], n=final_count, reasons=reasons)
    selected_ids = {p.paper_id for p in selected}
    final_papers = [p for _, _, p in pairs if p.paper_id in selected_ids]
    final_insights = [by_id[p.paper_id] for p in final_papers]
    return final_papers, final_insights


def apply_relevance_floor(
    papers: list[PaperMetadata],
) -> tuple[list[PaperMetadata], dict[str, float | int]]:
    """Drop candidates the reranker judged off-topic, before any expensive work.

    The bar is relative to the best candidate in this pool, so a broad topic
    keeps a full set while a narrow one shrinks honestly instead of being padded
    with off-topic leftovers. FINAL_PAPER_COUNT is a ceiling, not a quota.

    Papers with no relevance verdict (rerank failed or skipped them) are kept:
    absence of a judgement is not evidence of irrelevance. Exact-title matches
    (canonical/milestone papers, and paper-mode lookups) always pass — they were
    requested by name, not inferred from a topic.

    Every score is re-normalized here rather than trusted. This function is the
    one place a malformed verdict used to become fatal: comparing a string
    against a float raised a TypeError that the caller reported as "no relevant
    papers found", so a single bad value silently voided an entire run. Anything
    that cannot be read as a score is downgraded to "no verdict" and kept.
    """
    scores: dict[int, float] = {}
    unjudged = 0
    for paper in papers:
        score = normalize_relevance(paper.llm_relevance)
        if score is None:
            unjudged += 1
        else:
            scores[id(paper)] = score
    if not scores:
        return list(papers), {
            "relevance_floor": 0.0,
            "candidates_passed": len(papers),
            "candidates_filtered": 0,
            "candidates_unjudged": unjudged,
        }
    best = max(scores.values())
    floor = max(settings.MIN_TOPIC_RELEVANCE, best - settings.RELEVANCE_FLOOR_MARGIN)
    kept = [
        p
        for p in papers
        if p.is_canonical or id(p) not in scores or scores[id(p)] >= floor
    ]
    return kept, {
        "relevance_floor": floor,
        "candidates_passed": len(kept),
        "candidates_filtered": len(papers) - len(kept),
        "candidates_unjudged": unjudged,
    }


async def rank_papers(
    papers: list[PaperMetadata],
    topic: str,
    top_n: int | None = None,
    stats: dict | None = None,
) -> list[PaperMetadata]:
    """Rank candidates into a parse pool of at most ``top_n`` papers.

    ``stats``, when given, is filled with the relevance-floor outcome so the
    caller can report how many candidates were dropped and why the result set
    is smaller than ``top_n``.
    """
    if not papers:
        if stats is not None:
            stats.update(
                {
                    "relevance_floor": 0.0,
                    "candidates_passed": 0,
                    "candidates_filtered": 0,
                    "candidates_unjudged": 0,
                }
            )
        return []

    if top_n is None:
        # The parse pool, not the final count: this ranks the superset that
        # extraction draws from, so defaulting to the smaller final number
        # would shrink the pool and make the final cap unreachable.
        top_n = settings.PARSE_POOL_COUNT

    from research_agent.ranking.bm25_rank import bm25_rank
    from research_agent.ranking.llm_rerank import llm_rerank
    from research_agent.ranking.semantic_ranker import get_embedder

    scored = await bm25_rank(papers, topic)

    embedder = get_embedder()
    scored = embedder.rank(scored, topic)

    scored = combine_scores(scored)

    reranked = await llm_rerank(scored, topic)

    # Filter here, not at selection: everything downstream (PDF download, parse,
    # and one extraction LLM call per paper) is paid per pool member, so an
    # off-topic candidate dropped after parsing still cost a full extraction.
    kept, floor_stats = apply_relevance_floor(reranked)
    if stats is not None:
        stats.update(floor_stats)

    final = diversity_select(kept, n=top_n)

    return final


_PRIMARY_LABELS: dict[str, str] = {
    "canonical_milestone": "Canonical/milestone paper — guaranteed a final slot",
    "topic_relevance": "Selected for strong topical relevance",
    "citation_relevance": "Selected for high citation impact",
    "recent_development": "Selected as a recent development",
    "research_role": "Selected for its distinct research role",
    "diversity": "Selected for research-role diversity",
    "top_relevance": "Among the top-ranked papers for this topic",
}


def _pub_year(paper: PaperMetadata) -> int | None:
    date = paper.published_date or ""
    return int(date[:4]) if len(date) >= 4 and date[:4].isdigit() else None


def _recency_normalized(papers: list[PaperMetadata]) -> dict[str, float]:
    """Recency signal 0..1 relative to the newest paper in the set. Empty when
    fewer than two papers carry usable publication years."""
    years = {p.paper_id: y for p in papers if (y := _pub_year(p)) is not None}
    if len(years) < 2:
        return {}
    low, high = min(years.values()), max(years.values())
    if high <= low:
        return {}
    return {paper_id: (year - low) / (high - low) for paper_id, year in years.items()}


def _dominant_primary(
    paper: PaperMetadata,
    signals: SelectionSignals,
    reason_label: str | None,
) -> str:
    if paper.is_canonical:
        return "canonical_milestone"
    if reason_label == "diversity":
        return "diversity"
    continuous = {
        "semantic": signals.semantic_relevance,
        "keyword": signals.keyword_relevance,
        "citation": signals.citation_relevance,
        "recency": signals.recency,
    }
    best, best_value = None, 0.0
    for key, value in continuous.items():
        if value is not None and value > best_value:
            best, best_value = key, value
    if best == "recency":
        return "recent_development"
    if best == "citation":
        return "citation_relevance"
    if best in ("semantic", "keyword"):
        return "topic_relevance"
    if reason_label == "top_up":
        return "top_relevance"
    return "topic_relevance"


def _topic_relevance_phrase(signals: SelectionSignals) -> str | None:
    parts = []
    if signals.semantic_relevance is not None:
        parts.append(f"semantic {signals.semantic_relevance:.2f}")
    if signals.keyword_relevance is not None:
        parts.append(f"keyword {signals.keyword_relevance:.2f}")
    return "relevance: " + ", ".join(parts) if parts else None


def _why_selected_sentence(paper: PaperMetadata, reason: SelectionReason | None, signals: SelectionSignals) -> str:
    label = _PRIMARY_LABELS.get(reason.primary, reason.primary) if reason else ""
    parts = [f"{label}."] if label else []
    if reason and reason.research_role:
        parts.append(f"Research role: {reason.research_role}.")
    if reason and reason.topic_relevance:
        parts.append(f"Signals — {reason.topic_relevance}.")
    else:
        extras = []
        if signals.semantic_relevance is not None:
            extras.append(f"semantic relevance {signals.semantic_relevance:.2f}")
        if signals.keyword_relevance is not None:
            extras.append(f"keyword relevance {signals.keyword_relevance:.2f}")
        if signals.citation_relevance is not None:
            extras.append(f"citation relevance {signals.citation_relevance:.2f}")
        if signals.recency is not None:
            extras.append(f"recency {signals.recency:.2f}")
        if extras:
            parts.append("Measured " + ", ".join(extras) + ".")
    if signals.diversity:
        parts.append("Included as part of a diverse research-role selection.")
    return " ".join(parts).strip()


def annotate_selection(
    papers: list[PaperMetadata],
    reasons: dict[str, str] | None = None,
) -> None:
    """Stamp each selected paper with selection_reason + selection_signals
    derived from the actual ranking/selection data (never LLM-invented)."""
    if not papers:
        return
    citation_norm = _citation_normalized(papers)
    recency = _recency_normalized(papers)
    reasons = reasons or {}
    for paper in papers:
        signals = SelectionSignals(
            semantic_relevance=paper.semantic_score,
            keyword_relevance=paper.bm25_score,
            citation_relevance=citation_norm.get(paper.paper_id),
            recency=recency.get(paper.paper_id),
            diversity=reasons.get(paper.paper_id) == "diversity",
        )
        primary = _dominant_primary(paper, signals, reasons.get(paper.paper_id))
        role = paper.llm_role.value if paper.llm_role else None
        reason = SelectionReason(
            primary=primary,
            topic_relevance=_topic_relevance_phrase(signals),
            research_role=role,
            note=None,
        )
        paper.selection_reason = reason
        paper.selection_signals = signals


def annotate_selected_insights(papers: list[PaperMetadata], insights: list[PaperInsight]) -> None:
    """Copy the (already-annotated) selection fields onto their insights so the
    reason persists with the analysis and reaches the UI unchanged."""
    by_id = {p.paper_id: p for p in papers}
    for insight in insights:
        paper = by_id.get(insight.paper_id)
        if paper is None or paper.selection_reason is None:
            insight.selection_reason = None
            insight.selection_signals = None
            insight.why_selected = None
            continue
        insight.selection_reason = paper.selection_reason.model_copy(deep=True)
        insight.selection_signals = paper.selection_signals.model_copy(deep=True) if paper.selection_signals else None
        insight.why_selected = _why_selected_sentence(
            paper, insight.selection_reason, paper.selection_signals or SelectionSignals()
        )
