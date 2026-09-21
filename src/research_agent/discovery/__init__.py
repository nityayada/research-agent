from research_agent.discovery.arxiv_client import search_arxiv, search_many
from research_agent.discovery.dedup import deduplicate, normalize_arxiv_id
from research_agent.discovery.pipeline import DiscoverResult, discover_candidates
from research_agent.discovery.query_expansion import expand_queries, rule_based_expansion

__all__ = [
    "DiscoverResult",
    "deduplicate",
    "discover_candidates",
    "expand_queries",
    "normalize_arxiv_id",
    "rule_based_expansion",
    "search_arxiv",
    "search_many",
]
