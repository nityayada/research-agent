"""Offline evaluation metrics for research landscapes.

All functions operate on plain dicts/lists (see ``eval/fixtures/`` for the
shape) so they run with no network access and no LLM calls.

Expected shapes::

    paper    = {"paper_id": str, "title": str, "role": str | None,
                "categories": list[str]}
    insight  = {"paper_id": str, "problem": str, "research_question": str,
                "key_idea": str, "method": str, "architecture": str,
                "evidence": [{"claim": str, ...}]}
    theme    = {"theme": str, ...}
    timeline = [{"year": int | None, ...}]
"""

from __future__ import annotations

import re
from itertools import pairwise

REQUIRED_INSIGHT_FIELDS = (
    "problem",
    "research_question",
    "key_idea",
    "method",
    "architecture",
)


def _norm_id(ref: str) -> str:
    """Normalize an arXiv ID or title fragment for comparison."""
    ref = ref.strip().lower()
    ref = re.sub(r"v\d+$", "", ref)
    ref = re.sub(r"[^a-z0-9]", "", ref)
    return ref


def _paper_keys(paper: dict) -> set[str]:
    keys = {_norm_id(str(paper.get("paper_id", "")))}
    title = str(paper.get("title", ""))
    if title:
        keys.add(_norm_id(title))
    return {k for k in keys if k}


def match_must_have(selected: list[dict], must_have: list[str]) -> list[str]:
    """Return the must-have refs (in reference order) found in ``selected``."""
    pool: set[str] = set()
    for paper in selected:
        pool |= _paper_keys(paper)
    matched: list[str] = []
    for ref in must_have:
        if _norm_id(ref) in pool:
            matched.append(ref)
    return matched


def important_recall(selected: list[dict], must_have: list[str]) -> float:
    if not must_have:
        return 1.0
    return len(match_must_have(selected, must_have)) / len(must_have)


def precision_at_k(selected: list[dict], must_have: list[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = selected[:k]
    if not top_k:
        return 0.0
    return len(match_must_have(top_k, must_have)) / len(top_k)


def recall_at_k(selected: list[dict], must_have: list[str], k: int) -> float:
    if not must_have:
        return 1.0
    return len(match_must_have(selected[:k], must_have)) / len(must_have)


def diversity(selected: list[dict]) -> dict:
    roles = {str(p.get("role")) for p in selected if p.get("role")}
    categories: set[str] = set()
    for paper in selected:
        for cat in paper.get("categories", []) or []:
            categories.add(str(cat))
    return {
        "distinct_roles": len(roles),
        "distinct_categories": len(categories),
        "roles": sorted(roles),
    }


def extraction_completeness(insights: list[dict]) -> float:
    if not insights:
        return 0.0
    filled = 0
    total = len(insights) * len(REQUIRED_INSIGHT_FIELDS)
    for insight in insights:
        for field in REQUIRED_INSIGHT_FIELDS:
            if str(insight.get(field, "") or "").strip():
                filled += 1
    return filled / total if total else 0.0


def evidence_presence(insights: list[dict]) -> float:
    if not insights:
        return 0.0
    with_evidence = sum(1 for i in insights if (i.get("evidence", []) or []))
    return with_evidence / len(insights)


def theme_coverage(themes: list[dict], expected: list[str]) -> dict:
    names = [str(t.get("theme", "")).lower() for t in themes]
    matched = [e for e in expected if any(e.lower() in n or n in e.lower() for n in names)]
    return {
        "coverage": len(matched) / len(expected) if expected else 1.0,
        "matched": matched,
        "missing": [e for e in expected if e not in matched],
    }


def timeline_ordered(timeline: list[dict]) -> bool:
    years = [e.get("year") for e in timeline if e.get("year") is not None]
    return all(a <= b for a, b in pairwise(years))


def score_topic(
    topic_entry: dict,
    selected: list[dict],
    insights: list[dict],
    themes: list[dict],
    timeline: list[dict],
    k: int = 10,
) -> dict:
    must_have = topic_entry.get("must_have_papers", [])
    expected = topic_entry.get("expected_themes", [])
    min_papers = topic_entry.get("min_papers", 0)
    coverage = theme_coverage(themes, expected)
    return {
        "topic": topic_entry.get("name", ""),
        "selected_count": len(selected),
        "meets_min_papers": len(selected) >= min_papers,
        "important_recall": important_recall(selected, must_have),
        "precision_at_k": precision_at_k(selected, must_have, k),
        "recall_at_k": recall_at_k(selected, must_have, k),
        "matched_must_have": match_must_have(selected, must_have),
        "diversity": diversity(selected),
        "extraction_completeness": extraction_completeness(insights),
        "evidence_presence": evidence_presence(insights),
        "theme_coverage": coverage["coverage"],
        "theme_matched": coverage["matched"],
        "theme_missing": coverage["missing"],
        "timeline_ordered": timeline_ordered(timeline),
    }


def aggregate(scores: list[dict]) -> dict:
    if not scores:
        return {}
    keys = (
        "important_recall",
        "precision_at_k",
        "recall_at_k",
        "extraction_completeness",
        "evidence_presence",
        "theme_coverage",
    )
    return {key: sum(s[key] for s in scores) / len(scores) for key in keys} | {
        "topics": len(scores)
    }


# What the vision stage recorded about a figure it was asked to read.
# ``missing`` is not a status the pipeline writes: it is what a row stored before
# the feature existed looks like, and counting it as "skipped" would report an
# old run as a current failure.
_VISION_STATUSES = ("ok", "empty", "no_crop", "skipped", "missing")

# A figure this thin is the vision stage's actual target: the text layer and OCR
# together hold almost nothing, so a diagram label is only recoverable by looking.
# Eligibility deliberately calls the extraction helpers rather than repeating
# their arithmetic, so this cannot drift away from the gate it is measuring.
VISION_TEXT_GATE = 400


def figure_vision_health(figures: list[dict], nodes: list[dict] | None = None) -> dict:
    """Operational health of the figure-vision stage, plus its risk surface.

    Answers whether the stage runs and how often it reads something, which is
    the question an accuracy score is not needed for. It deliberately does *not*
    claim to measure accuracy: nothing here compares a read label against an
    independent ground truth, so a high ``ok`` rate means the model was reached
    and returned text, not that the text was right.

    ``nodes`` are serialized architecture nodes. Any carrying
    ``verified_via == "figure_vision"`` rest solely on a model reading its own
    output back, which is the only self-confirming evidence class in the system,
    so those are counted and listed separately as ``vision_only_nodes``. Nodes
    with no ``verified_via`` were stored before provenance was recorded and are
    reported as ``nodes_unattributed`` rather than guessed into a bucket.

    ``eligible_coverage`` is a ceiling, not a target: the extractor also stops
    after ``FIGURE_VISION_MAX_FIGURES`` per paper, so a run can leave eligible
    figures unread without anything failing.
    """
    from research_agent.extraction.figure_reader import (
        figure_stored_text,
        needs_vision_read,
    )
    counts = dict.fromkeys(_VISION_STATUSES, 0)
    models: set[str] = set()
    labels_read = 0
    figures_with_labels = 0
    eligible = 0

    for figure in figures or []:
        raw = figure.get("vision_status")
        status = str(raw) if raw else "missing"
        counts[status if status in counts else "missing"] += 1
        model = figure.get("vision_model")
        if model:
            models.add(str(model))
        text = str(figure.get("vision_text") or "").strip()
        if text:
            figures_with_labels += 1
            labels_read += len([ln for ln in text.splitlines() if ln.strip()])
        if needs_vision_read(figure_stored_text(figure)):
            eligible += 1

    node_list = nodes or []
    vision_only = sorted(
        str(n.get("name") or "")
        for n in node_list
        if n.get("verified_via") == "figure_vision"
    )
    attributed = sum(1 for n in node_list if n.get("verified_via"))

    return {
        "figures_total": len(figures or []),
        "figures_eligible": eligible,
        "figures_with_labels": figures_with_labels,
        "labels_read": labels_read,
        "mean_labels_per_read": (
            round(labels_read / figures_with_labels, 2) if figures_with_labels else 0.0
        ),
        "status_counts": counts,
        "ok_rate": round(counts["ok"] / len(figures), 4) if figures else 0.0,
        "eligible_coverage": (
            round(figures_with_labels / eligible, 4) if eligible else 0.0
        ),
        "models": sorted(models),
        "vision_only_node_count": len(vision_only),
        "vision_only_nodes": vision_only,
        "nodes_total": len(node_list),
        "nodes_unattributed": len(node_list) - attributed,
    }
