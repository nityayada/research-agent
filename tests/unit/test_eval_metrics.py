"""Unit tests for offline eval metrics (fixture-driven, no network/LLM)."""

import json
from pathlib import Path

from research_agent.eval.metrics import (
    aggregate,
    diversity,
    evidence_presence,
    extraction_completeness,
    important_recall,
    precision_at_k,
    recall_at_k,
    score_topic,
    theme_coverage,
    timeline_ordered,
)

FIXTURE = json.loads(
    (
        Path(__file__).parents[2]
        / "src"
        / "research_agent"
        / "eval"
        / "fixtures"
        / "sample_landscape.json"
    ).read_text()
)

RAG_ENTRY = {
    "name": "RAG",
    "must_have_papers": ["2005.11401", "2004.04906"],
    "expected_themes": ["retrieval", "evaluation", "generation"],
    "min_papers": 10,
}


def test_important_recall():
    assert important_recall(FIXTURE["selected"], RAG_ENTRY["must_have_papers"]) == 1.0
    assert important_recall(FIXTURE["selected"], ["0000.00000"]) == 0.0
    assert important_recall([], []) == 1.0


def test_precision_and_recall_at_k():
    selected = FIXTURE["selected"]
    must_have = RAG_ENTRY["must_have_papers"]
    assert precision_at_k(selected, must_have, 10) == 2 / 3
    assert recall_at_k(selected, must_have, 10) == 1.0
    assert precision_at_k(selected, must_have, 1) == 1.0
    assert recall_at_k(selected, must_have, 1) == 0.5
    assert precision_at_k([], must_have, 10) == 0.0
    assert precision_at_k(selected, must_have, 0) == 0.0


def test_diversity():
    div = diversity(FIXTURE["selected"])
    assert div["distinct_roles"] == 3
    assert div["distinct_categories"] == 2


def test_extraction_completeness():
    # 5/5 + 3/5 + 0/5 over 3 insights
    assert extraction_completeness(FIXTURE["insights"]) == 8 / 15
    assert extraction_completeness([]) == 0.0


def test_evidence_presence():
    assert evidence_presence(FIXTURE["insights"]) == 1 / 3
    assert evidence_presence([]) == 0.0


def test_theme_coverage():
    cov = theme_coverage(FIXTURE["themes"], RAG_ENTRY["expected_themes"])
    assert cov["coverage"] == 2 / 3
    assert sorted(cov["matched"]) == ["evaluation", "retrieval"]
    assert cov["missing"] == ["generation"]


def test_timeline_ordered():
    assert timeline_ordered(FIXTURE["timeline"]) is True
    assert timeline_ordered([{"year": 2022}, {"year": 2020}]) is False
    assert timeline_ordered([{"year": None}, {"year": 2020}]) is True


def test_score_topic_end_to_end():
    score = score_topic(
        RAG_ENTRY,
        selected=FIXTURE["selected"],
        insights=FIXTURE["insights"],
        themes=FIXTURE["themes"],
        timeline=FIXTURE["timeline"],
    )
    assert score["topic"] == "RAG"
    assert score["selected_count"] == 3
    assert score["meets_min_papers"] is False
    assert score["important_recall"] == 1.0
    assert score["timeline_ordered"] is True


def test_aggregate():
    agg = aggregate(
        [
            {
                "important_recall": 1.0,
                "precision_at_k": 0.5,
                "recall_at_k": 1.0,
                "extraction_completeness": 0.5,
                "evidence_presence": 0.5,
                "theme_coverage": 1.0,
            },
            {
                "important_recall": 0.0,
                "precision_at_k": 0.0,
                "recall_at_k": 0.0,
                "extraction_completeness": 1.0,
                "evidence_presence": 1.0,
                "theme_coverage": 0.0,
            },
        ]
    )
    assert agg["important_recall"] == 0.5
    assert agg["topics"] == 2
    assert aggregate([]) == {}
