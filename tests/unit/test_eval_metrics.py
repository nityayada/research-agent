"""Unit tests for offline eval metrics (fixture-driven, no network/LLM)."""

import json
from pathlib import Path

import pytest

from research_agent.eval.metrics import (
    aggregate,
    diversity,
    evidence_presence,
    extraction_completeness,
    figure_vision_health,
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


# --------------------------------------------------------------------------
# Figure-vision health: did the stage run, and what rests on it alone
# --------------------------------------------------------------------------


def _figure(**overrides) -> dict:
    """A stored figure row. Deliberately has no ``vision_status`` by default, which
    is what a row written before the feature existed looks like."""
    figure = {
        "figure_key": "figure_1",
        "text_text": "",
        "ocr_text": "",
        "caption": "Figure 1: the architecture.",
        "vision_text": "",
        "vision_model": None,
    }
    figure.update(overrides)
    return figure


def test_statuses_are_tallied_and_legacy_rows_are_separated():
    """A row stored before the feature existed has no status. Counting that as
    skipped would report an old run as a current failure."""
    figures = [
        _figure(vision_status="ok", vision_text="Feed Forward"),
        _figure(vision_status="empty"),
        _figure(vision_status="no_crop"),
        _figure(vision_status="skipped"),
        _figure(),
    ]
    counts = figure_vision_health(figures)["status_counts"]

    assert counts == {
        "ok": 1,
        "empty": 1,
        "no_crop": 1,
        "skipped": 1,
        "missing": 1,
    }


def test_an_unrecognised_status_is_not_silently_dropped():
    """A status nobody has seen must land somewhere countable, not vanish and make
    the totals disagree with the row count."""
    figures = [_figure(vision_status="something_new"), _figure()]
    health = figure_vision_health(figures)

    assert health["status_counts"]["missing"] == 2
    assert sum(health["status_counts"].values()) == health["figures_total"] == 2


def test_labels_are_counted_per_figure_not_per_character():
    figures = [
        _figure(vision_status="ok", vision_text="Feed Forward\n\nAdd & Norm\n"),
        _figure(vision_status="ok", vision_text="Encoder"),
    ]
    health = figure_vision_health(figures)

    assert health["figures_with_labels"] == 2
    assert health["labels_read"] == 3
    assert health["mean_labels_per_read"] == 1.5


def test_empty_read_is_not_counted_as_a_label():
    """ok with no text means the model returned nothing usable, which is a
    different outcome from a read that found labels."""
    health = figure_vision_health(
        [_figure(vision_status="ok", vision_text="   "), _figure(vision_status="empty")]
    )

    assert health["figures_with_labels"] == 0
    assert health["labels_read"] == 0
    assert health["mean_labels_per_read"] == 0.0


def test_eligibility_uses_the_extraction_gate():
    """Coverage is only meaningful against the figures the stage was meant to look
    at, so a figure the text layer already covers must not count as eligible."""
    thin = _figure(vision_status="ok", vision_text="Feed Forward")
    # Long enough that needs_vision_read() rejects it.
    thick = _figure(text_text="Encoder Decoder " * 60, vision_status="skipped")
    health = figure_vision_health([thin, thick])

    assert health["figures_total"] == 2
    assert health["figures_eligible"] == 1
    assert health["eligible_coverage"] == 1.0


def test_vision_only_nodes_are_listed_and_unattributed_ones_are_counted():
    """Provenance is computed from stored rows, so graphs written before it
    existed show up as unattributed rather than being counted as clean."""
    nodes = [
        {"name": "Feed Forward", "verified_via": "figure_vision"},
        {"name": "Encoder", "verified_via": "paper_text"},
        {"name": "Decoder", "verified_via": "figure_ocr"},
        {"name": "Old Node"},
    ]
    health = figure_vision_health([], nodes)

    assert health["vision_only_nodes"] == ["Feed Forward"]
    assert health["vision_only_node_count"] == 1
    assert health["nodes_total"] == 4
    assert health["nodes_unattributed"] == 1


def test_no_figures_and_no_nodes_is_not_a_division_by_zero():
    health = figure_vision_health([], [])

    assert health["figures_total"] == 0
    assert health["ok_rate"] == 0.0
    assert health["eligible_coverage"] == 0.0
    assert health["models"] == []


def test_health_report_labels_do_not_claim_accuracy():
    """The output is read as a quality number, so it has to say out loud that an
    ok rate is not one."""
    from research_agent.eval.run_eval import format_health

    text = format_health(
        {
            "papers_inspected": 1,
            "figures_total": 2,
            "figures_eligible": 2,
            "figures_with_labels": 1,
            "labels_read": 2,
            "mean_labels_per_read": 2.0,
            "status_counts": {
                "ok": 1,
                "empty": 1,
                "no_crop": 0,
                "skipped": 0,
                "missing": 0,
            },
            "ok_rate": 0.5,
            "eligible_coverage": 0.5,
            "models": ["meta/llama-3.2-11b-vision-instruct"],
            "vision_only_node_count": 0,
            "vision_only_nodes": [],
            "nodes_total": 0,
            "nodes_unattributed": 0,
        }
    )

    assert "not that the text was right" in text
    assert "meta/llama-3.2-11b-vision-instruct" in text


def test_vision_health_flag_answers_without_running_the_pipeline(monkeypatch, capsys):
    """The point of the flag is a fast read on the stage, so it has to short
    circuit before any topic is loaded or a pipeline is run."""
    from research_agent.eval import run_eval

    calls = []

    def _boom(*_a, **_k):
        calls.append("ran")
        raise AssertionError("--vision-health must not run the pipeline")

    monkeypatch.setattr(run_eval, "recent_analyzed_papers", lambda limit: ["p1", "p2"])
    monkeypatch.setattr(
        run_eval,
        "vision_health_report",
        lambda ids: {
            "papers_inspected": len(ids),
            "figures_total": 4,
            "figures_eligible": 3,
            "figures_with_labels": 2,
            "labels_read": 7,
            "mean_labels_per_read": 3.5,
            "status_counts": {
                "ok": 2,
                "empty": 1,
                "no_crop": 0,
                "skipped": 1,
                "missing": 0,
            },
            "ok_rate": 0.5,
            "eligible_coverage": 0.67,
            "models": ["meta/llama-3.2-11b-vision-instruct"],
            "vision_only_node_count": 1,
            "vision_only_nodes": ["Feed Forward"],
            "nodes_total": 3,
            "nodes_unattributed": 0,
        },
    )
    monkeypatch.setattr(run_eval, "load_topics", _boom)
    monkeypatch.setattr(run_eval, "asyncio", _boom)

    monkeypatch.setattr("sys.argv", ["run_eval", "--vision-health"])
    run_eval.main()

    out = capsys.readouterr().out
    assert "papers inspected      2" in out
    assert "Feed Forward" in out
    assert calls == []


def test_vision_health_flag_exits_when_nothing_has_been_analyzed(monkeypatch):
    from research_agent.eval import run_eval

    monkeypatch.setattr(run_eval, "recent_analyzed_papers", lambda limit: [])
    monkeypatch.setattr("sys.argv", ["run_eval", "--vision-health"])

    with pytest.raises(SystemExit):
        run_eval.main()
