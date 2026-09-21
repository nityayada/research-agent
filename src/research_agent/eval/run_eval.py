"""Run evaluation over reference topics and write JSON + Markdown reports.

Live mode (default) runs one topic through the real pipeline::

    PYTHONPATH=src uv run python -m research_agent.eval.run_eval --topic RAG

Full reference set (slow, uses arXiv + LLM quota)::

    PYTHONPATH=src uv run python -m research_agent.eval.run_eval --all

Offline mode scores pre-saved landscape JSONs with no network calls::

    PYTHONPATH=src uv run python -m research_agent.eval.run_eval \\
        --from-landscapes eval/fixtures/
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

from research_agent.eval.metrics import aggregate, score_topic

EVAL_DIR = Path(__file__).parent
DEFAULT_TOPICS = EVAL_DIR / "topics.yaml"
DEFAULT_OUT = EVAL_DIR / "reports"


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


def write_reports(scores: list[dict], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"report-{stamp}.json"
    md_path = out_dir / f"report-{stamp}.md"

    payload = {"scores": scores, "aggregate": aggregate(scores)}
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
    md_path.write_text("\n".join(lines) + "\n")
    return json_path, md_path


async def score_live(topics: list[dict]) -> list[dict]:
    from research_agent.workflows.graph import run_research

    scores = []
    for entry in topics:
        state = await run_research(entry["name"])
        adapted = adapt_state(state)
        scores.append(score_topic(entry, **adapted))
    return scores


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
    args = parser.parse_args()

    topics = load_topics(args.topics)
    if args.topic:
        topics = [t for t in topics if t["name"].lower() == args.topic.lower()]
        if not topics:
            raise SystemExit(f"unknown topic: {args.topic}")
    elif not args.all and args.from_landscapes is None:
        topics = topics[:1]

    if args.from_landscapes is not None:
        scores = score_offline(topics, args.from_landscapes)
    else:
        scores = asyncio.run(score_live(topics))

    json_path, md_path = write_reports(scores, args.out)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
