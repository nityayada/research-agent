from __future__ import annotations

from typing import Any

from research_agent.discovery.arxiv_client import search_many
from research_agent.discovery.dedup import deduplicate
from research_agent.discovery.query_expansion import expand_queries
from research_agent.models.schemas import PaperMetadata


class DiscoverResult:
    def __init__(
        self,
        topic: str,
        expanded_queries: list[str],
        papers: list[PaperMetadata],
        raw_count: int,
        removed_count: int,
        errors: list[str],
    ):
        self.topic = topic
        self.expanded_queries = expanded_queries
        self.papers = papers
        self.raw_count = raw_count
        self.removed_count = removed_count
        self.errors = errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "expanded_queries": self.expanded_queries,
            "raw_count": self.raw_count,
            "deduplicated_count": self.raw_count - self.removed_count,
            "final_count": len(self.papers),
            "errors": self.errors,
        }


async def discover_candidates(
    topic: str, max_results_per_query: int = 25, n_queries: int = 6
) -> DiscoverResult:
    expanded = await expand_queries(topic, n=n_queries)
    search_results = await search_many(expanded, max_results_per_query=max_results_per_query)

    unique, removed = deduplicate(search_results["papers"])

    return DiscoverResult(
        topic=topic,
        expanded_queries=expanded,
        papers=unique,
        raw_count=search_results["raw_count"],
        removed_count=removed,
        errors=search_results["errors"],
    )
