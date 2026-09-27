from __future__ import annotations

import asyncio
import logging
import uuid

from research_agent.config.settings import settings
from research_agent.discovery.arxiv_client import search_many
from research_agent.discovery.citation_client import enrich_citations
from research_agent.discovery.dedup import deduplicate
from research_agent.discovery.query_expansion import expand_queries
from research_agent.extraction.chunker import chunk_document
from research_agent.extraction.paper_extractor import (
    build_analysis_digest,
    extract_insights,
    validate_insights,
)
from research_agent.extraction.pdf_processor import process_paper
from research_agent.llm.client import is_llm_degraded, last_llm_error
from research_agent.mapping.landscape import generate_landscape
from research_agent.mapping.reading_path import generate_reading_path
from research_agent.mapping.theme_relationship import detect_relationships, detect_themes
from research_agent.mapping.timeline import build_timeline
from research_agent.models.schemas import PaperInsight, PaperMetadata, PaperRole
from research_agent.ranking.pipeline import rank_papers, select_final_papers
from research_agent.workflows.state import ResearchWorkflowState

_log = logging.getLogger(__name__)

# Matches the Phase 1 decision: 25 arXiv results per expanded query.
_DISCOVERY_MAX_RESULTS = 25


def _errors(state: ResearchWorkflowState) -> list[str]:
    return list(state.get("errors", []))


async def expand_queries_node(state: ResearchWorkflowState) -> dict:
    topic = state.get("topic", "")
    errors = _errors(state)
    try:
        expanded = await expand_queries(topic)
        queries = expanded.get("queries", [])
        canonical_titles = expanded.get("canonical_titles", [])
        reason = expanded.get("error")
        if reason:
            # The fallback path (no key, LLM error, empty result) must say
            # why — an unexplained rule-based expansion hid a dead model.
            errors = [*errors, f"expand_queries: {reason}"]
    except Exception as exc:  # noqa: BLE001
        queries = []
        canonical_titles = []
        errors = [*errors, f"expand_queries: {exc}"]
    # The exact user topic is always searched (an acronym like "RAG" must
    # still match), and near-identical queries are collapsed so one weak
    # expansion can't starve discovery of unique candidates.
    seen: set[str] = set()
    ordered = []
    for query in [topic, *queries]:
        key = query.strip().casefold()
        if key and key not in seen:
            seen.add(key)
            ordered.append(query.strip())
    return {"expanded_queries": ordered, "canonical_titles": canonical_titles, "errors": errors}


def _normalize_title(title: str) -> str:
    """Case/whitespace-folded title, trailing punctuation stripped."""
    return " ".join(title.casefold().split()).strip(" .!?\"'()[]{}")


def _matches_canonical_title(title: str, canonical_titles: list[str]) -> bool:
    if not title or not canonical_titles:
        return False
    folded = _normalize_title(title)
    return any(folded == _normalize_title(t) for t in canonical_titles)


_EMPTY_RESULT = {"papers": [], "raw_count": 0, "errors": []}


async def discover_node(state: ResearchWorkflowState) -> dict:
    topic = state.get("topic", "")
    queries = state.get("expanded_queries", []) or [topic]
    canonical_titles = state.get("canonical_titles", [])
    title_queries = [f'ti:"{topic}"'] if topic else []
    canonical_queries = [f'ti:"{t}"' for t in canonical_titles if t.strip()]
    try:
        tasks: list = [
            search_many([*queries, *title_queries], max_results_per_query=_DISCOVERY_MAX_RESULTS)
        ]
        if canonical_queries:
            tasks.append(search_many(canonical_queries, max_results_per_query=25))
        results = await asyncio.gather(*tasks)
    except Exception as exc:  # noqa: BLE001
        return {"candidate_papers": [], "errors": [*_errors(state), f"discover: {exc}"]}

    base_results = results[0]
    canon_results = results[1] if len(results) > 1 else _EMPTY_RESULT

    all_papers = base_results.get("papers", []) + canon_results.get("papers", [])
    unique, removed = deduplicate(all_papers)

    # arXiv ti: is a substring phrase match, so a title like "Attention Is All
    # You Need" also returns e.g. "Attention is All You Need? Good Embeddings…"
    # (a different paper). Only flag a paper as canonical (milestone/founding)
    # when its normalized title EXACTLY equals one of the requested titles.
    canonical_ids: set[str] = set()
    for paper in unique:
        if _matches_canonical_title(paper.title, canonical_titles):
            paper.is_canonical = True
            canonical_ids.add(paper.paper_id)

    meta = dict(state.get("run_metadata", {}))
    meta.update(
        {
            "raw_count": base_results.get("raw_count", 0) + canon_results.get("raw_count", 0),
            "removed_count": removed,
            "candidate_count": len(unique),
            "canonical_count": len(canonical_ids),
        }
    )
    errors = [
        *_errors(state),
        *base_results.get("errors", []),
        *canon_results.get("errors", []),
    ]
    return {"candidate_papers": unique, "run_metadata": meta, "errors": errors}


async def citations_node(state: ResearchWorkflowState) -> dict:
    """Attach OpenAlex citation counts to candidates (optional, never fatal)."""
    candidates = state.get("candidate_papers", [])
    cit_errors: list[str] = []
    try:
        counts = await enrich_citations([p.paper_id for p in candidates], errors=cit_errors)
    except Exception as exc:  # noqa: BLE001
        counts = {}
        cit_errors.append(f"citations: {type(exc).__name__}: {exc}")
        _log.warning("citations_node: %s", exc)
    for paper in candidates:
        count = counts.get(paper.paper_id.lower())
        if count is not None:
            paper.citation_count = count
    meta = dict(state.get("run_metadata", {}))
    meta.update({"cited_count": len(counts)})
    out: dict = {"candidate_papers": candidates, "run_metadata": meta}
    # A silent cited_count=0 hid a throttled Semantic Scholar; say why.
    if cit_errors:
        out["errors"] = [*_errors(state), *cit_errors]
    return out


def _enforce_cap(papers: list[PaperMetadata], cap: int) -> list[PaperMetadata]:
    """Trim to `cap` papers, always keeping canonical (milestone) ones.

    Both the parse pool and the final selection guarantee canonical papers a
    slot; without a cap that guarantee grows the list past the configured
    count (user-visible as "6 papers" for a 5-paper target). Canonicals are
    kept and the lowest-ranked non-canonical papers are evicted instead.
    Survivor order is preserved.
    """
    if len(papers) <= cap:
        return papers
    canonical = [p for p in papers if p.is_canonical]
    others = [p for p in papers if not p.is_canonical]
    trimmed = canonical + others[: max(cap - len(canonical), 0)]
    order = {id(p): i for i, p in enumerate(papers)}
    trimmed.sort(key=lambda p: order[id(p)])
    return trimmed


async def rank_node(state: ResearchWorkflowState) -> dict:
    candidates = state.get("candidate_papers", [])
    topic = state.get("topic", "")
    try:
        # Rank a superset (parse pool) so PDF/OCR failures later can't shrink
        # the final landscape below FINAL_PAPER_COUNT.
        pool = await rank_papers(candidates, topic, top_n=settings.PARSE_POOL_COUNT)
        # Canonical titles (milestone/founding papers) were explicitly requested
        # by the resourced query; guarantee them a parse slot even if keyword
        # relevance ranked them low. The cap is enforced after (evicting the
        # lowest-ranked non-canonical papers) so the pool never exceeds
        # PARSE_POOL_COUNT.
        pool_ids = {p.paper_id for p in pool}
        for candidate in candidates:
            if candidate.is_canonical and candidate.paper_id not in pool_ids:
                pool.append(candidate)
                pool_ids.add(candidate.paper_id)
        pool = _enforce_cap(pool, settings.PARSE_POOL_COUNT)
        meta = dict(state.get("run_metadata", {}))
        meta.update(
            {"ranked_count": len(pool), "selected_count": len(pool), "parse_pool": len(pool)}
        )
        return {
            "ranked_papers": pool,
            "selected_papers": pool,
            "run_metadata": meta,
        }
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*_errors(state), f"rank: {exc}"]}


async def parse_node(state: ResearchWorkflowState) -> dict:
    papers = state.get("selected_papers", [])
    # Bounded parallel downloads/parses (blocking work runs via to_thread so a
    # 16-paper pool doesn't serialize into 16× the slowest PDF).
    semaphore = asyncio.Semaphore(5)

    async def _parse_one(
        paper: PaperMetadata,
    ) -> tuple[str, dict | None, str | None]:
        async with semaphore:
            try:
                parsed = await asyncio.to_thread(process_paper, paper)
            except Exception as exc:  # noqa: BLE001
                return paper.paper_id, None, f"parse {paper.paper_id}: {exc}"
        try:
            # Chunking must never fail parsing: the whole text still works.
            chunks = chunk_document(parsed, paper.paper_id)
        except Exception as exc:  # noqa: BLE001
            _log.warning("chunking failed for %s: %s", paper.paper_id, exc)
            chunks = []
        # One budgeted, section-aware digest per paper (abstract -> method ->
        # results -> conclusion) replaces the old blind 3000-char truncation.
        digest = build_analysis_digest(chunks)
        return (
            paper.paper_id,
            {
                "paper_id": paper.paper_id,
                "title": paper.title,
                "text": parsed.get("text", ""),
                # Page-level texts are the only page mapping the parser
                # produces — dropping them here used to erase every page
                # number from the rest of the pipeline.
                "page_texts": parsed.get("page_texts", []),
                "sections": parsed.get("sections", []),
                "chunks": chunks,
                "digest": digest["digest"],
                "digest_chunk_ids": digest["chunk_ids"],
                "digest_coverage": digest["coverage"],
                "page_count": parsed.get("page_count", 0),
                "ocr_used": parsed.get("ocr_used", False),
                "pdf_sha256": parsed.get("pdf_sha256"),
                "extractor_version": parsed.get("extractor_version"),
                "extracted_at": parsed.get("extracted_at"),
            },
            None,
        )

    errors = _errors(state)
    failed: list[str] = []
    documents: list[dict] = []
    for paper_id, doc, err in await asyncio.gather(*[_parse_one(p) for p in papers]):
        if err:
            errors.append(err)
            failed.append(paper_id)
        elif doc is not None:
            documents.append(doc)
    meta = dict(state.get("run_metadata", {}))
    meta.update({"parsed_count": len(documents), "failed_papers": failed})
    return {"documents": documents, "errors": errors, "run_metadata": meta}


async def _extract_one(paper: PaperMetadata, doc: dict) -> tuple[object | None, list[str]]:
    """Extract a single paper's insights; never raises (errors are returned).

    Metadata-only insights (LLM extraction unavailable, e.g. quota exhausted)
    are expected to have empty fields by design, so they skip the per-field
    validation noise and surface one concise warning instead. Genuine
    extractions still get their per-field validation warnings."""
    problems: list[str] = []
    try:
        # Prefer the budgeted section-aware digest (whole-paper coverage with
        # page/section/chunk headers); fall back to raw text for documents
        # produced before digests existed (e.g. older unit fixtures).
        insight = await extract_insights(
            paper,
            doc.get("digest") or doc.get("text", ""),
            doc.get("sections", []),
        )
    except Exception as exc:  # noqa: BLE001
        return None, [f"extract {paper.paper_id}: {exc}"]
    if getattr(insight, "is_metadata_only", False):
        # Report the actual LLM failure (retired model, bad key, quota...)
        # instead of the old generic "extraction failed" guess.
        detail = last_llm_error()
        if detail:
            note = detail if len(detail) <= 240 else detail[:237] + "..."
        elif is_llm_degraded():
            note = "LLM quota exhausted"
        else:
            note = "extraction failed"
        problems.append(
            f"extract {paper.paper_id}: {note}; metadata summary used (no full-text analysis)"
        )
        return insight, problems
    for problem in validate_insights(insight):
        problems.append(f"validate {paper.paper_id}: {problem}")
    return insight, problems


async def extract_node(state: ResearchWorkflowState) -> dict:
    papers = {p.paper_id: p for p in state.get("selected_papers", [])}
    documents = state.get("documents", [])
    errors = _errors(state)
    pairs = [
        (papers[doc["paper_id"]], doc) for doc in documents if doc.get("paper_id", "") in papers
    ]
    # Concurrent LLM calls (bounded): 16 serial extractions previously meant
    # one slow response stalled the whole stage. Low concurrency keeps output
    # tokens per minute under provider tier limits (e.g. Groq on_demand OTPM).
    semaphore = asyncio.Semaphore(3)

    async def _bounded(
        paper: PaperMetadata,
        doc: dict,
    ) -> tuple[object | None, list[str]]:
        async with semaphore:
            return await _extract_one(paper, doc)

    insights: list = []
    for insight, problems in await asyncio.gather(*[_bounded(paper, doc) for paper, doc in pairs]):
        errors.extend(problems)
        if insight is not None:
            insights.append(insight)
    # Explain *why* the page is metadata-only exactly once, instead of 5
    # "missing required field" warnings per degraded paper.
    if is_llm_degraded() and insights:
        errors.append(
            "llm-degraded: LLM quota was exhausted during extraction; papers have "
            "metadata-only summaries. Retry after the quota resets for full "
            "text analysis."
        )
    return {"paper_insights": insights, "errors": errors}


def _usable_insight(insight: object) -> bool:
    """True when extraction filled the fields the whole `paper_insights` pass
    treats as required (problem, research_question, key_idea, method,
    architecture). Rate-limited/truncated extractions stay detectable so a
    guaranteed canonical slot can upgrade them to a richer metadata summary."""
    required = ("problem", "research_question", "key_idea", "method", "architecture")
    return all(bool(getattr(insight, field, "")) for field in required)


def _placeholder_insight(paper: PaperMetadata) -> PaperInsight:
    """Metadata-derived PaperInsight so a canonical paper whose PDF failed to
    parse/extract still surfaces in the landscape and UI (never silently
    dropped). Fills the fields the UI renders while staying honest about the
    paper being included by guarantee rather than full analysis."""
    abstract = paper.abstract or ""
    summary = " ".join(abstract.split())[:240]
    return PaperInsight(
        paper_id=paper.paper_id,
        title=paper.title,
        year=_extract_year_from(paper.published_date),
        problem=summary or paper.title,
        key_idea=(
            "Milestone/founding paper for this topic, guaranteed a slot by the "
            "citation-aware pipeline."
        ),
        related_concepts=["milestone", "foundational"],
        paper_role=PaperRole.FOUNDATIONAL,
        is_metadata_only=True,
    )


def _extract_year_from(published_date: str | None) -> int | None:
    if not published_date or len(published_date) < 4:
        return None
    try:
        return int(published_date[:4])
    except ValueError:
        return None


def _final_key(paper: PaperMetadata) -> tuple:
    """Canonical (milestone) papers first, then the rest — each bucket by
    citation/combined score so the most-important papers lead the overview."""
    if paper.is_canonical:
        return (0, -(paper.citation_count or 0), -(paper.combined_score or 0))
    return (1, -(paper.combined_score or 0), -(paper.citation_count or 0))


async def select_node(state: ResearchWorkflowState) -> dict:
    """Trim the parse pool down to the final papers that actually extracted.

    Runs after extraction so the final set only contains papers with usable
    insights, and rewrites state (selected_papers + paper_insights) so every
    downstream stage reflects exactly the final landscape. Canonical
    (milestone/founding) papers are guaranteed a final slot even when their PDF
    failed to parse or extraction was rate-limited (metadata placeholder).
    """
    try:
        insights = state.get("paper_insights", [])
        papers_by_id = {p.paper_id: p for p in state.get("selected_papers", [])}
        all_insights_by_id = {i.paper_id: i for i in insights}
        selected, selected_insights = select_final_papers(insights, papers_by_id)
        selected_ids = {p.paper_id for p in selected}
        errors = _errors(state)

        # Guarantee canonical papers a slot (rank only guarantees a *pool*
        # slot; parse/extract failures could still drop them silently).
        for paper in papers_by_id.values():
            if not paper.is_canonical:
                continue
            insight = all_insights_by_id.get(paper.paper_id)
            if insight is None or not _usable_insight(insight):
                reason = "parse/extract failed" if insight is None else "extraction incomplete"
                errors.append(
                    f"select: canonical paper {paper.paper_id} has no usable insight "
                    f"({reason}); included a metadata summary so it stays visible."
                )
                insight = _placeholder_insight(paper)
            if paper.paper_id not in selected_ids:
                selected.append(paper)
                selected_insights.append(insight)
                selected_ids.add(paper.paper_id)
            else:
                # Already selected but with an unusable (rate-limited) insight:
                # upgrade it so the guaranteed slot renders a real summary.
                current = all_insights_by_id.get(paper.paper_id)
                idx = next(
                    (
                        i
                        for i, ins in enumerate(selected_insights)
                        if ins.paper_id == paper.paper_id
                    ),
                    None,
                )
                if idx is not None and not _usable_insight(current):
                    selected_insights[idx] = insight

        # Order: canonical/milestone papers first (by citations), then the rest
        # by combined score — so the overview and sidebar lead with the most
        # important papers.
        target = settings.FINAL_PAPER_COUNT
        if len(selected) > target:
            # Canonical guarantee above can push past the cap; evict the
            # lowest-ranked non-canonical papers so the UI never shows more
            # than FINAL_PAPER_COUNT. Insights stay aligned via paper_id.
            selected = _enforce_cap(selected, target)
            keep_ids = {p.paper_id for p in selected}
            selected_insights = [i for i in selected_insights if i.paper_id in keep_ids]
        if len(selected) > 1:
            ordered = sorted(zip(selected, selected_insights), key=lambda t: _final_key(t[0]))
            selected = [p for p, _ in ordered]
            selected_insights = [i for _, i in ordered]

        meta = dict(state.get("run_metadata", {}))
        meta.update({"selected_count": len(selected)})
        if len(selected) < target:
            failed = list(meta.get("failed_papers", []))
            if failed:
                reason = f"{len(failed)} paper(s) failed to parse: {', '.join(failed[:8])}"
            else:
                reason = f"only {len(insights)} paper(s) produced insights"
            errors.append(f"select: {len(selected)}/{target} papers available ({reason})")
        return {
            "selected_papers": selected,
            "paper_insights": selected_insights,
            "run_metadata": meta,
            "errors": errors,
        }
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*_errors(state), f"select: {exc}"]}


async def map_node(state: ResearchWorkflowState) -> dict:
    insights = state.get("paper_insights", [])
    try:
        theme_errors: list[str] = []
        rel_errors: list[str] = []
        themes, relationships = await asyncio.gather(
            detect_themes(insights, errors=theme_errors),
            detect_relationships(insights, errors=rel_errors),
        )
        out: dict = {"themes": themes, "relationships": relationships}
        # A silent fallback here rendered theme "general" + 0 relationships;
        # record why so the UI shows the cause, not the symptom.
        errs = [
            *[f"map/themes: {e}" for e in theme_errors],
            *[f"map/relationships: {e}" for e in rel_errors],
        ]
        if errs:
            out["errors"] = [*_errors(state), *errs]
        return out
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*_errors(state), f"map: {exc}"]}


async def timeline_node(state: ResearchWorkflowState) -> dict:
    try:
        return {"timeline": build_timeline(state.get("paper_insights", []))}
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*_errors(state), f"timeline: {exc}"]}


async def reading_path_node(state: ResearchWorkflowState) -> dict:
    try:
        return {"reading_path": generate_reading_path(state.get("paper_insights", []))}
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*_errors(state), f"reading_path: {exc}"]}


async def landscape_node(state: ResearchWorkflowState) -> dict:
    try:
        landscape = generate_landscape(
            state.get("topic", ""),
            state.get("paper_insights", []),
            state.get("themes", []),
            state.get("relationships", []),
            state.get("timeline", []),
            state.get("reading_path", []),
        )
        meta = dict(state.get("run_metadata", {}))
        meta.update({"status": "completed"})
        return {"research_landscape": landscape, "run_metadata": meta}
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*_errors(state), f"landscape: {exc}"]}


def ensure_run_id(state: ResearchWorkflowState) -> dict:
    if state.get("run_id"):
        return {}
    return {"run_id": str(uuid.uuid4())}
