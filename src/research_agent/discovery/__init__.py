from research_agent.discovery.arxiv_client import search_arxiv, search_many
from research_agent.discovery.dedup import deduplicate, normalize_arxiv_id
from research_agent.discovery.exact_match import (
    ExactMatchProbe,
    detect_exact_paper_match,
    find_exact_title_matches,
    probe_exact_paper_match,
    select_unique_exact_match,
)
from research_agent.discovery.pipeline import DiscoverResult, discover_candidates
from research_agent.discovery.query_expansion import expand_queries, rule_based_expansion

__all__ = [
    "DiscoverResult",
    "ExactMatchProbe",
    "deduplicate",
    "detect_exact_paper_match",
    "discover_candidates",
    "expand_queries",
    "find_exact_title_matches",
    "normalize_arxiv_id",
    "probe_exact_paper_match",
    "rule_based_expansion",
    "search_arxiv",
    "search_many",
    "select_unique_exact_match",
]
