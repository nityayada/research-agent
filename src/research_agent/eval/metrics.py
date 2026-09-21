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
