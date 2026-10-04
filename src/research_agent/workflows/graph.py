from __future__ import annotations

import functools
import inspect
import uuid

from langgraph.graph import END, START, StateGraph

from research_agent.storage import db as store
from research_agent.workflows import nodes
from research_agent.workflows.state import ResearchWorkflowState, initial_state


def _bound_to_run(node):
    """Bind the run id into the logging context before a node executes.

    LangGraph runs each node in a fresh context, so a contextvar set in one node
    is invisible to the next — an earlier version of this relied on that
    propagation and wrote ``run_id = NULL`` on every LLM call. Re-binding per
    node is what makes the attribution work, and doing it here rather than in
    each node means a node added later is covered by default instead of
    silently losing its run attribution.

    The async and sync paths are kept distinct because LangGraph decides how to
    invoke a node from whether the wrapper is a coroutine function; a single
    sync wrapper would make every async node a coroutine that is never awaited.
    """
    if inspect.iscoroutinefunction(node):

        @functools.wraps(node)
        async def async_wrapper(state):
            store.set_current_run_id(state.get("run_id"))
            return await node(state)

        return async_wrapper

    @functools.wraps(node)
    def wrapper(state):
        store.set_current_run_id(state.get("run_id"))
        return node(state)

    return wrapper


def build_graph():
    graph = StateGraph(ResearchWorkflowState)
    graph.add_node("ensure_run_id", _bound_to_run(nodes.ensure_run_id))
    graph.add_node("expand_queries", _bound_to_run(nodes.expand_queries_node))
    graph.add_node("discover", _bound_to_run(nodes.discover_node))
    graph.add_node("citations", _bound_to_run(nodes.citations_node))
    graph.add_node("rank", _bound_to_run(nodes.rank_node))
    graph.add_node("parse", _bound_to_run(nodes.parse_node))
    graph.add_node("extract", _bound_to_run(nodes.extract_node))
    graph.add_node("select", _bound_to_run(nodes.select_node))
    graph.add_node("map", _bound_to_run(nodes.map_node))
    graph.add_node("timeline", _bound_to_run(nodes.timeline_node))
    graph.add_node("reading_path", _bound_to_run(nodes.reading_path_node))
    graph.add_node("landscape", _bound_to_run(nodes.landscape_node))
    # Terminal and side-effect only: it writes the run summary and returns no
    # state, so it cannot influence the landscape that was just produced.
    graph.add_node("record_run", nodes.record_run_node)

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
    graph.add_edge("landscape", "record_run")
    graph.add_edge("record_run", END)
    return graph.compile()


async def run_research(topic: str, run_id: str | None = None) -> dict:
    """Run the full Topic -> Research Landscape pipeline."""
    app = build_graph()
    state = initial_state(topic, run_id or str(uuid.uuid4()))
    return await app.ainvoke(state)