"""Exact paper-title lookup: turn "Attention Is All You Need" into one paper.

A research topic and a paper title are different requests. When the user's
query *is* a paper's title, a five-paper landscape answers a question nobody
asked — it returns papers with similar titles ("Not All Attention Is All You
Need", "Forget Attention: Importance-Aware..."), spends budget analysing PDFs
the user never wanted, and synthesizes a field overview for a single document.

This module decides that deterministically, with no LLM call:

* one arXiv ``ti:"<topic>"`` query (the same one discovery already issues, so
  an exact-match lookup costs no extra network round-trip);
* the arXiv title search is a *substring phrase* match, so near-identical titles
  come back too — a paper counts only when its normalized title is **exactly**
  equal to the normalized query;
* exactly one such paper must exist. Two exact matches mean the query is
  genuinely ambiguous (a title shared across versions), and guessing between
  them would be worse than falling back to a landscape.

The result is advisory: callers use it to choose a run *mode*, never to fabricate
a match. No confident match simply means "no exact paper found".
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from research_agent.discovery.arxiv_client import search_many
from research_agent.models.schemas import PaperMetadata

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExactMatchProbe:
    """The outcome of an exact-title lookup, including why it found nothing.

    ``match`` alone is not enough for the caller: "this is not a paper title"
    and "arXiv is rate-limiting us" both yield no match, but only the second one
    means the run that follows is going to be thin, so it has to be warnable.
    """

    match: PaperMetadata | None
    rate_limited: bool = False
    timed_out: bool = False
    failed: bool = False


def normalize_title(title: str) -> str:
    """Case/whitespace-folded title with trailing punctuation stripped.

    Mirrors the canonical-title comparison used by discovery so an exact match
    means the same thing everywhere in the pipeline.
    """
    return " ".join(title.casefold().split()).strip(" .!?\"'()[]{}")


def find_exact_title_matches(papers: list[PaperMetadata], topic: str) -> list[PaperMetadata]:
    """Every retrieved paper whose normalized title equals the query's."""
    wanted = normalize_title(topic or "")
    if not wanted:
        return []
    return [p for p in papers if p.title and normalize_title(p.title) == wanted]


def select_unique_exact_match(
    papers: list[PaperMetadata], topic: str
) -> PaperMetadata | None:
    """The one paper the query names exactly, or None.

    None covers every non-answer honestly: no match at all, more than one exact
    match (ambiguous title), or an empty query.
    """
    matches = find_exact_title_matches(papers, topic)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        _log.info(
            "exact-title lookup for %r found %d matches (%s); not guessing",
            topic,
            len(matches),
            ", ".join(m.paper_id for m in matches),
        )
    return None


async def detect_exact_paper_match(
    topic: str, max_results: int = 25
) -> PaperMetadata | None:
    """Look up ``topic`` on arXiv and return the single exactly-matching paper.

    Never raises: a lookup failure means "no exact match", which simply leaves
    the run in field-research mode.
    """
    return (await probe_exact_paper_match(topic, max_results)).match


async def probe_exact_paper_match(
    topic: str, max_results: int = 25
) -> ExactMatchProbe:
    """Look up ``topic``, reporting *why* there was no answer.

    The caller is ``POST /research``, which cannot create a job until this
    finishes, so a probe that fails has to be both cheap and visible. Returning
    only a match left the API unable to distinguish "not a paper title" from
    "arXiv is rate-limiting this IP" — and those deserve very different
    messages, since the second one predicts a thin run.

    Bounded twice over: a single attempt, and a hard timeout. Either way the
    outcome is "no exact match" and the run continues in field mode, because
    failing to recognise a title is never fatal.
    """
    if not (topic or "").strip():
        return ExactMatchProbe(None)
    from research_agent.config.settings import settings

    try:
        result = await asyncio.wait_for(
            search_many(
                [f'ti:"{topic}"'],
                max_results_per_query=max_results,
                max_attempts=settings.EXACT_MATCH_MAX_ATTEMPTS,
            ),
            timeout=settings.EXACT_MATCH_TIMEOUT,
        )
    except TimeoutError:
        _log.info(
            "exact-title lookup timed out after %ss for %r; continuing in field mode",
            settings.EXACT_MATCH_TIMEOUT,
            topic,
        )
        return ExactMatchProbe(None, timed_out=True)
    except Exception as exc:  # noqa: BLE001
        _log.info("exact-title lookup failed for %r: %s", topic, exc)
        return ExactMatchProbe(None, failed=True)
    match = select_unique_exact_match(result.get("papers", []), topic)
    if match is not None:
        _log.info("exact paper match for %r: %s (%s)", topic, match.paper_id, match.title)
    # Only an explicit rate limit is reported as one. A single failed query can
    # be any transient fault, and warning "arXiv is rate limiting" for a DNS
    # blip would train users to ignore the warning that matters.
    return ExactMatchProbe(match, rate_limited=bool(result.get("rate_limited")))
