from __future__ import annotations

import uuid

from langgraph.graph import END, START, StateGraph

from research_agent.workflows import nodes
from research_agent.workflows.state import ResearchWorkflowState, initial_state


def build_graph():
    graph = StateGraph(ResearchWorkflowState)
    graph.add_node("ensure_run_id", nodes.ensure_run_id)
    graph.add_node("expand_queries", nodes.expand_queries_node)
    graph.add_node("discover", nodes.discover_node)
    graph.add_node("citations", nodes.citations_node)
    graph.add_node("rank", nodes.rank_node)
    graph.add_node("parse", nodes.parse_node)
    graph.add_node("extract", nodes.extract_node)
    graph.add_node("select", nodes.select_node)
    graph.add_node("map", nodes.map_node)
    graph.add_node("timeline", nodes.timeline_node)
    graph.add_node("reading_path", nodes.reading_path_node)
    graph.add_node("landscape", nodes.landscape_node)

    graph.add_edge(START, "ensure_run_id")
    graph.add_edge("ensure_run_id", "expand_queries")
    graph.add_edge("expand_queries", "discover")
    graph.add_edge("discover", "citations")
    graph.add_edge("citations", "rank")
    graph.add_edge("rank", "parse")
    graph.add_edge("parse", "extract")
    graph.add_edge("extract", "select")
    graph.add_edge("select", "map")
    graph.add_edge("map", "timeline")
    graph.add_edge("timeline", "reading_path")
    graph.add_edge("reading_path", "landscape")
    graph.add_edge("landscape", END)
    return graph.compile()


async def run_research(topic: str, run_id: str | None = None) -> dict:
    """Run the full Topic -> Research Landscape pipeline."""
    app = build_graph()
    state = initial_state(topic, run_id or str(uuid.uuid4()))
    return await app.ainvoke(state)
