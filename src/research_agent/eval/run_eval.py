"""Run evaluation over reference topics and write JSON + Markdown reports.

Live mode (default) runs one topic through the real pipeline::

    PYTHONPATH=src uv run python -m research_agent.eval.run_eval --topic RAG

Full reference set (slow, uses arXiv + LLM quota)::

    PYTHONPATH=src uv run python -m research_agent.eval.run_eval --all

Offline mode scores pre-saved landscape JSONs with no network calls::

    PYTHONPATH=src uv run python -m research_agent.eval.run_eval \\
        --from-landscapes eval/fixtures/

Figure-vision health alone, straight from the database, with no pipeline run::

    PYTHONPATH=src uv run python -m research_agent.eval.run_eval --vision-health
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

from research_agent.eval.metrics import (
    aggregate,
    figure_vision_health,
    score_topic,
)

EVAL_DIR = Path(__file__).parent
DEFAULT_TOPICS = EVAL_DIR / "topics.yaml"
DEFAULT_OUT = EVAL_DIR / "reports"

# How many recently analyzed papers --vision-health inspects by default.
DEFAULT_HEALTH_PAPERS = 8


def _dump(value) -> dict | list:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return value


def adapt_state(state: dict) -> dict:
    """Convert a ``run_research`` final state into metric input shapes."""
    selected = [
        {
            "paper_id": p.get("paper_id", ""),
            "title": p.get("title", ""),
            "role": (
                p.get("llm_role", {}).get("value")
                if isinstance(p.get("llm_role"), dict)
                else p.get("llm_role")
            ),
            "categories": p.get("categories", []),
        }
        for p in (_dump(p) for p in state.get("selected_papers", []))
    ]
    insights = [
        {
            k: i.get(k, "") if k != "evidence" else i.get("evidence", [])
            for k in (
                "paper_id",
                "problem",
                "research_question",
                "key_idea",
                "method",
                "architecture",
                "evidence",
            )
        }
        for i in (_dump(i) for i in state.get("paper_insights", []))
    ]
    themes = [_dump(t) for t in state.get("themes", [])]
    timeline = state.get("timeline", [])
    return {
        "selected": selected,
        "insights": insights,
        "themes": themes,
        "timeline": timeline,
    }


def load_topics(path: Path) -> list[dict]:
    with open(path) as f:
        return yaml.safe_load(f).get("topics", [])


def collect_vision_inputs(paper_ids: list[str]) -> tuple[list[dict], list[dict]]:
    """Load stored figures and architecture nodes for the given papers.

    Read back from the database rather than from a live state dict so the health
    of a run can be inspected long after it finished. Nodes come from the stored
    graph, which means graphs written before provenance existed contribute to
    ``nodes_unattributed`` instead of being silently counted as clean.
    """
    from research_agent.storage import db as store

    figures: list[dict] = []
    nodes: list[dict] = []
    with store.session_scope() as session:
        for paper_id in paper_ids:
            figures.extend(store.load_figures(session, paper_id))
            analysis = store.load_analysis(session, paper_id)
            graph = getattr(analysis, "architecture_graph", None)
            if graph is not None:
                nodes.extend(
                    node.model_dump(mode="json")
                    for node in graph.nodes
                )
    return figures, nodes


def vision_health_report(paper_ids: list[str]) -> dict:
    """Figure-vision health across papers, as printed by --vision-health."""
    figures, nodes = collect_vision_inputs(paper_ids)
    health = figure_vision_health(figures, nodes)
    health["papers_inspected"] = len(paper_ids)
    return health


def recent_analyzed_papers(limit: int) -> list[str]:
    """Paper IDs with a stored analysis, most recent first.

    Ordered by when the analysis was written rather than by paper, so the default
    view shows the current state of the pipeline instead of whatever ran first.
    """
    from research_agent.storage import db as store

    with store.session_scope() as session:
        rows = (
            session.query(store.PaperInsightModel)
            .order_by(store.PaperInsightModel.analyzed_at.desc())
            .limit(limit)
            .all()
        )
        return [row.paper_id for row in rows if row.paper_id]


def format_health(health: dict) -> str:
    counts = health["status_counts"]
    lines = [
        "Figure vision health",
        f"  papers inspected      {health['papers_inspected']}",
        (
            f"  figures               {health['figures_total']}"
            f" ({health['figures_eligible']} thin enough to need a read)"
        ),
        "  status                "
        + ", ".join(f"{name}={counts[name]}" for name in sorted(counts)),
        f"  ok rate               {health['ok_rate']:.0%}",
        (
            f"  labels read           {health['labels_read']}"
            f" across {health['figures_with_labels']} figure(s),"
            f" mean {health['mean_labels_per_read']} per read"
        ),
        f"  models                {', '.join(health['models']) or 'none recorded'}",
        (
            f"  vision-only nodes     {health['vision_only_node_count']}"
            f" of {health['nodes_total']}"
            f" ({health['nodes_unattributed']} unattributed)"
        ),
    ]
    if health["vision_only_nodes"]:
        lines.append("    needing review:      "
                     + ", ".join(health["vision_only_nodes"]))
    lines.append(
        "  note: ok means the model was reached and returned text, not that "
        "the text was right."
    )
    return "\n".join(lines)


def write_reports(
    scores: list[dict], out_dir: Path, health: dict | None = None
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"report-{stamp}.json"
    md_path = out_dir / f"report-{stamp}.md"

    payload = {"scores": scores, "aggregate": aggregate(scores)}
    if health:
        payload["figure_vision_health"] = health
    json_path.write_text(json.dumps(payload, indent=2))

    lines = ["# Eval Report", ""]
    agg = payload["aggregate"]
    if agg:
        lines.append("## Aggregate")
        lines.append("")
        for key, value in agg.items():
            lines.append(
                f"- {key}: {value:.3f}" if isinstance(value, float) else f"- {key}: {value}"
            )
        lines.append("")
    lines.append("## Per-topic")
    lines.append("")
    lines.append("| topic | recall | P@10 | R@10 | complete | evidence | themes | timeline ok |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in scores:
        lines.append(
            f"| {s['topic']} | {s['important_recall']:.2f} | {s['precision_at_k']:.2f} | "
            f"{s['recall_at_k']:.2f} | {s['extraction_completeness']:.2f} | "
            f"{s['evidence_presence']:.2f} | {s['theme_coverage']:.2f} | "
            f"{s['timeline_ordered']} |"
        )
    if health:
        lines.extend(["## Figure vision health", "", format_health(health), ""])
    md_path.write_text("\n".join(lines) + "\n")
    return json_path, md_path


async def score_live(topics: list[dict]) -> tuple[list[dict], dict]:
    """Score topics through the real pipeline, and report vision health.

    Returns the health block too so a live report describes the figure-vision
    stage alongside the landscape metrics. Health is read back from storage
    rather than scraped off the state dict, so it measures what was persisted.
    """
    from research_agent.workflows.graph import run_research

    scores = []
    paper_ids: list[str] = []
    for entry in topics:
        state = await run_research(entry["name"])
        adapted = adapt_state(state)
        scores.append(score_topic(entry, **adapted))
        paper_ids.extend(p["paper_id"] for p in adapted["selected"] if p["paper_id"])
    return scores, vision_health_report(sorted(set(paper_ids)))


def score_offline(topics: list[dict], landscapes_dir: Path) -> list[dict]:
    by_topic = {}
    for path in landscapes_dir.glob("*.json"):
        data = json.loads(path.read_text())
        by_topic[data.get("topic", path.stem)] = data
    scores = []
    for entry in topics:
        data = by_topic.get(entry["name"], {})
        scores.append(
            score_topic(
                entry,
                selected=data.get("selected", []),
                insights=data.get("insights", []),
                themes=data.get("themes", []),
                timeline=data.get("timeline", []),
            )
        )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate research landscapes.")
    parser.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--from-landscapes", type=Path, default=None)
    parser.add_argument("--topic", type=str, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument(
        "--vision-health",
        action="store_true",
        help="Print figure-vision health for recently analyzed papers and exit, "
        "without running the pipeline.",
    )
    parser.add_argument(
        "--health-papers",
        type=int,
        default=DEFAULT_HEALTH_PAPERS,
        help="How many recent papers --vision-health inspects.",
    )
    args = parser.parse_args()

    if args.vision_health:
        paper_ids = recent_analyzed_papers(args.health_papers)
        if not paper_ids:
            raise SystemExit("no stored analyses found; run the pipeline first")
        print(format_health(vision_health_report(paper_ids)))
        return

    topics = load_topics(args.topics)
    if args.topic:
        topics = [t for t in topics if t["name"].lower() == args.topic.lower()]
        if not topics:
            raise SystemExit(f"unknown topic: {args.topic}")
    elif not args.all and args.from_landscapes is None:
        topics = topics[:1]

    health = None
    if args.from_landscapes is not None:
        scores = score_offline(topics, args.from_landscapes)
    else:
        scores, health = asyncio.run(score_live(topics))

    json_path, md_path = write_reports(scores, args.out, health)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    if health:
        print()
        print(format_health(health))


if __name__ == "__main__":
    main()
