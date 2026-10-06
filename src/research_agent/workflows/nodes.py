from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import UTC, datetime

from research_agent.config.settings import settings
from research_agent.discovery.arxiv_client import search_many
from research_agent.discovery.citation_client import enrich_citations
from research_agent.discovery.dedup import deduplicate
from research_agent.discovery.query_expansion import expand_queries
from research_agent.extraction.analysis_cache import (
    analysis_cache_key,
    load_cached_insight,
    store_cached_insight,
)
from research_agent.extraction.chunker import chunk_document
from research_agent.extraction.graph_extractor import graph_digest_budget
from research_agent.extraction.paper_extractor import (
    ExtractionInvalidError,
    build_analysis_digest,
    build_failed_insight,
    extract_insights,
    extraction_digest_budget,
    select_deep_pass_sections,
    validate_insights,
)
from research_agent.extraction.pdf_processor import EXTRACTOR_VERSION, process_paper
from research_agent.llm.client import (
    is_llm_degraded,
    token_bucket_throttled_for_run,
    token_bucket_wait_for_run,
)
from research_agent.llm.router import LLMAllModelsFailed
from research_agent.mapping.landscape import generate_landscape
from research_agent.mapping.reading_path import generate_reading_path
from research_agent.mapping.theme_relationship import detect_relationships, detect_themes
from research_agent.mapping.timeline import build_timeline
from research_agent.models.schemas import (
    FailureCategory,
    PaperAnalysisStatus,
    PaperInsight,
    PaperMetadata,
    RunStatus,
)
from research_agent.ranking.pipeline import (
    annotate_selected_insights,
    annotate_selection,
    build_corpus_context,
    is_usable_insight,
    rank_papers,
    resolve_corpus_limits,
    resolve_max_themes,
    select_final_papers,
)
from research_agent.storage import db as store
from research_agent.storage.db import current_run_id
from research_agent.synthesis.topic_overview import generate_topic_overview
from research_agent.utils import timing
from research_agent.workflows.state import ResearchWorkflowState

_log = logging.getLogger(__name__)

# Matches the Phase 1 decision: 25 arXiv results per expanded query.
_DISCOVERY_MAX_RESULTS = 25


def _errors(state: ResearchWorkflowState) -> list[str]:
    return list(state.get("errors", []))


def _is_advisory_error(error: str) -> bool:
    """True for a failure that degrades no property of the output.

    Citations only add a number beside a paper: they gate no ranking decision,
    no extraction, and no evidence quote, so a throttled Semantic Scholar must
    not turn the run's status into ``degraded``. Status is reserved for a
    genuinely spent LLM budget (invariants 6 and 12); a citation failure is
    reported as ``citations_unavailable`` in ``run_metadata`` instead.

    Matched on content rather than on which node appended it, because the API
    failure path merges errors from callers that are not ``citations_node``.
    """
    lowered = error.casefold()
    return lowered.startswith("citations:") or "citation enrichment failed" in lowered


def _attach_timings(meta: dict) -> None:
    """Fold this run's wall-clock breakdown and provider wait into ``meta``.

    Called from the last node that returns run_metadata, so the numbers
    describe every stage that ran. Both wait fields are tracked in the LLM
    client because that is where the sleep actually happens, and both are
    separate from ``llm_degraded`` on purpose -- a minute-level throttle is
    transient and must not mark the run degraded.

    ``token_bucket_wait_ms`` is a SUM (counts overlapping sleeps repeatedly,
    unsafe to compare with elapsed time); ``token_bucket_throttled_ms`` is the
    UNION (wall clock with at least one call blocked), which is the one to
    compare against the run total.
    """
    run_id = current_run_id()
    meta.update(timing.snapshot(run_id))
    meta["token_bucket_wait_ms"] = round(token_bucket_wait_for_run(run_id) * 1000)
    # Union of waits, not their sum: wall clock during which ≥1 call of this run
    # was blocked. Compare this against total runtime; the summed value above
    # counts overlapping sleeps repeatedly and must not be read as elapsed time.
    meta["token_bucket_throttled_ms"] = round(
        token_bucket_throttled_for_run(run_id) * 1000
    )


def _is_paper_mode(state: ResearchWorkflowState) -> bool:
    """True when the query named one specific paper (see discovery.exact_match)."""
    return state.get("run_mode") == "paper"


async def expand_queries_node(state: ResearchWorkflowState) -> dict:
    topic = state.get("topic", "")
    errors = _errors(state)
    if _is_paper_mode(state):
        # The query is already a paper title: there is nothing to expand. The
        # LLM call is skipped outright — its only job is inventing search
        # variants for a *field* query, and every variant here is off-topic by
        # construction.
        return {
            "expanded_queries": [topic],
            "canonical_titles": [],
            "errors": errors,
        }
    try:
        with timing.stage("expand"):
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
    if _is_paper_mode(state):
        # The exact-match lookup already fetched and seeded this paper before
        # the run started; there is nothing left to discover. Return no
        # candidate key at all so the seeded list passes through untouched.
        candidates = state.get("candidate_papers", [])
        meta = dict(state.get("run_metadata", {}))
        meta.update(
            {
                "raw_count": len(candidates),
                "candidate_count": len(candidates),
                "canonical_count": sum(1 for p in candidates if p.is_canonical),
                "removed_count": 0,
                "mode": "paper",
            }
        )
        return {"run_metadata": meta, "errors": _errors(state)}
    queries = state.get("expanded_queries", []) or [topic]
    canonical_titles = state.get("canonical_titles", [])
    title_queries = [f'ti:"{topic}"'] if topic else []
    canonical_queries = [f'ti:"{t}"' for t in canonical_titles if t.strip()]
    try:
        with timing.stage("arxiv_search"):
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
        with timing.stage("citations"):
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
    # A silent cited_count=0 hid a throttled Semantic Scholar; say why. The
    # reason goes into run_metadata rather than `errors`, because record_run_node
    # reads any entry in `errors` as a reason to set status=degraded -- and a
    # throttled citation provider is not a spent LLM budget (invariants 6, 12).
    # It stays readable through run_metadata, so cited_count=0 remains
    # distinguishable from never having looked (invariant 5).
    if cit_errors:
        meta["citations_unavailable"] = True
        meta["citations_error"] = "; ".join(cit_errors)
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
    # Resolved from run_mode rather than read from the global setting, so a
    # single-paper run gets a one-paper pool and a field run gets a superset
    # wide enough to still fill its final count after failures.
    parse_pool_size, _ = resolve_corpus_limits(state.get("run_mode"), state.get("profile"))
    try:
        # Rank a superset (parse pool) so PDF/OCR failures later can't shrink
        # the final landscape below the final count.
        if _is_paper_mode(state):
            # One paper, already chosen by exact title: reranking it against the
            # title that *is* it would burn an LLM call to learn nothing.
            pool = list(candidates)
            floor_stats = {
                "relevance_floor": 0.0,
                "candidates_passed": len(pool),
                "candidates_filtered": 0,
            }
        else:
            floor_stats = {}
            with timing.stage("rerank"):
                pool = await rank_papers(
                    candidates, topic, top_n=parse_pool_size, stats=floor_stats
                )
        # Canonical titles (milestone/founding papers) were explicitly requested
        # by the resourced query; guarantee them a parse slot even if keyword
        # relevance ranked them low. The cap is enforced after (evicting the
        # lowest-ranked non-canonical papers) so the pool never exceeds
        # parse_pool_size.
        pool_ids = {p.paper_id for p in pool}
        for candidate in candidates:
            if candidate.is_canonical and candidate.paper_id not in pool_ids:
                pool.append(candidate)
                pool_ids.add(candidate.paper_id)
        pool = _enforce_cap(pool, parse_pool_size)
        meta = dict(state.get("run_metadata", {}))
        meta.update(
            {"ranked_count": len(pool), "selected_count": len(pool), "parse_pool": len(pool)}
        )
        meta.update(floor_stats)
        errors = _errors(state)
        if candidates and not pool:
            searched = state.get("expanded_queries", []) or [topic]
            tried = "; ".join(searched[:6])
            # "Nothing was relevant" and "we could not tell whether anything was
            # relevant" are different failures and must not share one message. A
            # malformed verdict used to raise inside apply_relevance_floor, land
            # in the except below, and leave the pool empty — so a run whose
            # scoring had simply broken was reported to the user as a confident
            # claim that arXiv held no relevant papers. Only claim irrelevance
            # when candidates really were scored and really were all too low.
            scored_then_filtered = (floor_stats.get("candidates_filtered") or 0) > 0
            if scored_then_filtered:
                errors = [
                    *errors,
                    (
                        f"rank: no candidate cleared the relevance bar for {topic!r} "
                        f"(searched: {tried})"
                    ),
                ]
                meta["no_relevant_papers"] = True
            else:
                # Candidates existed and none were dropped for being off-topic,
                # so the empty pool is a selection or scoring problem, not a
                # relevance verdict. Fall back to the heuristic order rather than
                # reporting a verdict that was never reached.
                pool = _enforce_cap(list(candidates), parse_pool_size)
                meta.update(
                    {
                        "ranked_count": len(pool),
                        "selected_count": len(pool),
                        "parse_pool": len(pool),
                    }
                )
                errors = [
                    *errors,
                    (
                        f"rank: relevance scoring produced no usable verdict for "
                        f"{topic!r}; kept the top {len(pool)} candidate(s) by "
                        f"retrieval score instead (searched: {tried})"
                    ),
                ]
                meta["relevance_scoring_degraded"] = True
        return {
            "ranked_papers": pool,
            "selected_papers": pool,
            "run_metadata": meta,
            "errors": errors,
        }
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*_errors(state), f"rank: {exc}"]}


def _persist_figures(paper_id: str, figures: list[dict]) -> None:
    """Store a paper's figure records (captions, page numbers, OCR text).

    Saved here, at parse time, rather than with the analysis: figures are
    produced by parsing and are useful on their own — the evidence panel must
    still be able to show that a figure existed and whose labels were
    unreadable when the extraction call failed. Never fatal; a storage problem
    costs the figure panel, not the paper.
    """
    if not figures:
        return
    try:
        with store.session_scope() as session:
            store.save_figures(session, paper_id, figures, EXTRACTOR_VERSION)
    except Exception as exc:  # noqa: BLE001
        _log.warning("figure store skipped for %s: %s", paper_id, exc)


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
        _persist_figures(paper.paper_id, parsed.get("figures") or [])
        # One budgeted, section-aware digest per paper (abstract -> method ->
        # results -> conclusion) replaces the old blind 3000-char truncation.
        #
        # Sized to the LARGEST of the two per-paper request budgets: the graph
        # call is a single-purpose request with a small schema, so it can carry
        # far more paper than the field-extraction call can. Digest selection is
        # deterministic and round-robin across sections, so the extraction call
        # truncates this same digest to its own smaller budget and still gets a
        # balanced sample — the extra text costs only the graph call.
        figures = parsed.get("figures")
        digest = build_analysis_digest(
            chunks,
            budget_chars=max(
                extraction_digest_budget(figures),
                graph_digest_budget(figures),
            ),
        )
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
                # Figure records (captions + OCR text) detected during parsing.
                # Without these in the doc dict the extraction step saw no
                # figures at all, so every figure-sourced claim was silently
                # unavailable despite the parser having produced them.
                "figures": parsed.get("figures") or [],
                "page_count": parsed.get("page_count", 0),
                "ocr_used": parsed.get("ocr_used", False),
                "cached_extraction": parsed.get("cached", False),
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


# Failure categories ordered by how definitively they explain an analysis
# failure (a run that hit both quota and a transient error reports quota).
_CATEGORY_PRIORITY = (
    FailureCategory.QUOTA_EXHAUSTED,
    FailureCategory.RETIRED_MODEL,
    FailureCategory.AUTH_OR_CONFIG,
    FailureCategory.CONTEXT_LENGTH,
    FailureCategory.RATE_LIMITED,
    FailureCategory.TIMEOUT,
    FailureCategory.PROVIDER_UNAVAILABLE,
    FailureCategory.MALFORMED_JSON,
    FailureCategory.INVALID_RESPONSE,
    FailureCategory.UNKNOWN,
)


def _worst_attempt_category(attempts: list[dict]) -> str:
    seen = {a.get("category") for a in attempts or []}
    for category in _CATEGORY_PRIORITY:
        if category.value in seen:
            return category.value
    return FailureCategory.UNKNOWN.value


def _save_analysis_only(insight: PaperInsight) -> None:
    """Persist an already-complete analysis without an extra observability
    row. Used when a stored analysis is amended in place (e.g. selection
    metadata annotated after extraction) — never counts as a retry attempt.
    Never fatal."""
    try:
        with store.session_scope() as session:
            store.save_analysis(session, insight, attempt=False)
    except Exception as exc:  # noqa: BLE001
        _log.warning("analysis re-save skipped for %s: %s", insight.paper_id, exc)


def _persist_analysis(insight: PaperInsight, attempts: int = 1) -> None:
    """Store the (complete or failed) analysis + one observability row. Never
    fatal: the in-memory result always survives a store failure."""
    try:
        complete = insight.status == PaperAnalysisStatus.ANALYSIS_COMPLETE
        with store.session_scope() as session:
            store.save_analysis(session, insight)
            store.log_llm_call(
                session,
                stage="extract",
                status="success" if complete else "failed",
                paper_id=insight.paper_id,
                provider=insight.provider,
                model=insight.model,
                failure_category=None if complete else insight.analysis_fail_category,
                attempts=attempts,
            )
    except Exception as exc:  # noqa: BLE001
        _log.warning("analysis persistence skipped for %s: %s", insight.paper_id, exc)


async def _extract_one(
    paper: PaperMetadata, doc: dict, deep_pass: bool = False
) -> tuple[object | None, list[str]]:
    """Extract a single paper's insights; never raises (errors are returned).

    Success returns a validated, provenance-stamped insight. Any failure
    returns a failed-status record with a labelled abstract fallback (never a
    fake "complete" insight) plus the reason, and persists both outcomes.
    """
    problems: list[str] = []
    paper_id = paper.paper_id
    cached_extraction = bool(doc.get("cached_extraction", False))
    text = doc.get("digest") or doc.get("text", "")
    scope = "full_text" if text.strip() else "abstract_only"
    source = text if scope == "full_text" else (paper.abstract or "")
    sections = doc.get("sections", []) or []
    section_texts = {
        s.get("title", ""): s.get("content", "")
        for s in sections
        if isinstance(s, dict) and s.get("content")
    }
    deep_sections = select_deep_pass_sections(sections) if deep_pass else []
    # Stored figure records for this paper. They go into the same extraction
    # call as the text digest and are re-read by the validator to check any
    # figure-sourced claim, so no extra LLM call is spent on them.
    figures = doc.get("figures") or []

    # Deterministic DB-backed cache: reuse a stored COMPLETE full-text analysis
    # when the paper content hash + prompt/schema versions + model/provider all
    # match the current run (see extraction/analysis_cache.py). A repeated
    # topic therefore avoids burning new LLM quota on already-analyzed papers.
    cache_key: str | None = None
    if settings.LLM_CACHE_ENABLED and scope == "full_text":
        cache_key = analysis_cache_key(
            paper_id,
            doc.get("pdf_sha256"),
            model=settings.LLM_MODEL,
            provider=settings.LLM_PROVIDER or "groq",
            scope=scope,
            deep_pass=deep_pass,
        )
        cached = load_cached_insight(cache_key)
        if cached is not None:
            _persist_analysis(cached)
            problems = [
                (
                    f"cached {paper_id}: reused stored analysis "
                    f"({cached.provider}/{cached.model})"
                )
            ]
            _log.info(
                "%s | extraction=cached | analysis=%s | model=%s/%s | "
                "cached_extraction=%s",
                paper_id,
                cached.status.value,
                cached.provider,
                cached.model,
                cached_extraction,
            )
            return cached, problems

    def _fail(error: str, category: str, attempts: int = 1) -> tuple[object, list[str]]:
        failed = build_failed_insight(paper, error, category)
        # Quota exhaustion is a known, retryable cause — mark the paper
        # DEGRADED (not a generic FAILED) so the run's status math and the UI
        # say exactly why full-text analysis is missing.
        if category == FailureCategory.QUOTA_EXHAUSTED.value:
            failed.status = PaperAnalysisStatus.ANALYSIS_DEGRADED
        _persist_analysis(failed, attempts=attempts)
        _log.info(
            "%s | extraction=%s | analysis=%s | reason=%s | cached_extraction=%s",
            paper_id,
            "success" if text.strip() else "no_text",
            failed.status.value,
            category,
            cached_extraction,
        )
        return failed, [
            (
                f"extract {paper_id}: full-text analysis unavailable "
                f"({category}: {error[:160]}); abstract fallback stored"
            )
        ]

    if not source.strip():
        return _fail("no extractable text or abstract", FailureCategory.INVALID_RESPONSE.value)
    try:
        # Prefer the budgeted section-aware digest (whole-paper coverage with
        # page/section/chunk headers); fall back to raw text for documents
        # produced before digests existed (e.g. older unit fixtures).
        insight = await extract_insights(
            paper,
            source,
            sections,
            scope=scope,
            section_texts=section_texts or None,
            deep_pass_sections=deep_sections or None,
            figures=figures,
        )
    except LLMAllModelsFailed as exc:
        category = _worst_attempt_category(exc.attempts)
        detail = (exc.attempts[0].get("error", "") if exc.attempts else "") or str(exc)
        return _fail(f"{category}: {detail}"[:300], category, attempts=max(len(exc.attempts), 1))
    except ExtractionInvalidError as exc:
        return _fail(str(exc)[:300], FailureCategory.MALFORMED_JSON.value)
    except Exception as exc:  # noqa: BLE001
        return _fail(f"{type(exc).__name__}: {exc}"[:300], FailureCategory.UNKNOWN.value)
    for problem in validate_insights(insight, figures=figures):
        problems.append(f"validate {paper_id}: {problem}")
    _persist_analysis(insight)
    if cache_key is not None and insight.status == PaperAnalysisStatus.ANALYSIS_COMPLETE:
        store_cached_insight(cache_key, insight)
    _log.info(
        "%s | extraction=%s | analysis=%s | model=%s/%s | cached_extraction=%s",
        paper_id,
        "success",
        insight.status.value if isinstance(insight.status, PaperAnalysisStatus) else insight.status,
        insight.provider,
        insight.model,
        cached_extraction,
    )
    return insight, problems


async def extract_node(state: ResearchWorkflowState) -> dict:
    papers = {p.paper_id: p for p in state.get("selected_papers", [])}
    documents = state.get("documents", [])
    errors = _errors(state)
    pairs = [
        (papers[doc["paper_id"]], doc) for doc in documents if doc.get("paper_id", "") in papers
    ]
    # Concurrent LLM calls (bounded, configurable): 16 serial extractions
    # previously meant one slow response stalled the whole stage. Low
    # concurrency keeps output tokens per minute under provider tier limits
    # (e.g. Groq on_demand OTPM). LLM_PER_PAPER_DELAY_MS optionally paces a
    # large batch against a steady-state quota budget.
    semaphore = asyncio.Semaphore(settings.LLM_MAX_CONCURRENT_ANALYSES)
    delay_s = max(0.0, settings.LLM_PER_PAPER_DELAY_MS / 1000)
    # Optional deep pass for the top-ranked papers (config-gated, default off).
    deep_ids: set[str] = set()
    top_n = settings.LLM_DEEP_PASS_TOP_N or 0
    if top_n > 0:
        ranked = sorted(papers.values(), key=lambda p: p.combined_score or 0.0, reverse=True)
        deep_ids = {p.paper_id for p in ranked[:top_n] if (p.combined_score or 0.0) > 0}

    async def _bounded(
        paper: PaperMetadata,
        doc: dict,
    ) -> tuple[object | None, list[str]]:
        async with semaphore:
            if delay_s:
                await asyncio.sleep(delay_s)
            # Per-paper, because "one paper took 300s" and "twelve papers took
            # 25s each" need different fixes and the same total hides which.
            with timing.paper_stage("extract", paper.paper_id):
                return await _extract_one(paper, doc, deep_pass=paper.paper_id in deep_ids)

    insights: list = []
    failed_ids: list[str] = []
    # Lazy rank-ordered extraction. parse already downloaded every pool paper,
    # but the LLM analysis is the run's dominant cost, so behind-schedule work
    # stops the moment the profile's final count is met. Canonical (milestone)
    # papers are explicitly requested and always analyzed first; the rest go in
    # rank order, so a failure just falls through to the next-ranked paper
    # (backfill) instead of shrinking the set.
    _, extract_target = resolve_corpus_limits(state.get("run_mode"), state.get("profile"))
    order = {p.paper_id: i for i, p in enumerate(state.get("ranked_papers", []))}

    def _work_order(paper: PaperMetadata) -> tuple[int, int]:
        return (0 if paper.is_canonical else 1, order.get(paper.paper_id, 1 << 30))

    pairs.sort(key=lambda t: _work_order(t[0]))

    attempted = 0
    usable = 0
    concurrency = settings.LLM_MAX_CONCURRENT_ANALYSES
    pending = iter(pairs)
    # Track the launch index per task so results are emitted in deterministic
    # paper order (pairs order): concurrent completions otherwise interleave
    # [second_wave, first_wave] and reorder everything downstream.
    task_index: dict[asyncio.Task, int] = {}
    in_flight: set[asyncio.Task] = set()
    results: list[tuple[int, object | None, list[str]]] = []

    def _launch_next() -> bool:
        nonlocal attempted
        try:
            paper, doc = next(pending)
        except StopIteration:
            return False
        task = asyncio.create_task(_bounded(paper, doc))
        task_index[task] = attempted  # launch order, 0-based
        in_flight.add(task)
        attempted += 1
        return True

    while len(in_flight) < concurrency and _launch_next():
        pass

    while in_flight:
        done, _ = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            in_flight.discard(task)
            index = task_index.pop(task)
            if task.cancelled():
                continue
            insight, problems = task.result()
            results.append((index, insight, problems))
            if insight is None:
                continue
            status_value = _status_value(insight)
            if status_value != PaperAnalysisStatus.ANALYSIS_COMPLETE.value:
                failed_ids.append(insight.paper_id)
            elif _usable_insight(insight):
                usable += 1
        # Stop burning quota once the target is met (further work can only add
        # redundancy) or as soon as the LLM goes degraded (more calls would only
        # fabricate abstract-only summaries). Either way cancel in-flight work
        # so none of it keeps charging the provider.
        if usable >= extract_target or is_llm_degraded():
            for task in in_flight:
                task.cancel()
            await asyncio.gather(*in_flight, return_exceptions=True)
            break
        while len(in_flight) < concurrency and _launch_next():
            pass

    # Emit in pairs order regardless of which task finished first.
    results.sort(key=lambda r: r[0])
    insights = [r[1] for r in results if r[1] is not None]
    for _, _, problems in results:
        errors.extend(problems)

    meta = dict(state.get("run_metadata", {}))
    meta["extract_target"] = extract_target
    meta["extract_attempted"] = attempted
    degraded_count = sum(
        1
        for i in insights
        if _status_value(i) == PaperAnalysisStatus.ANALYSIS_DEGRADED.value
    )
    if failed_ids:
        # failed_papers means "no usable analysis", not just "parse crashed" —
        # a paper that parsed fine but failed LLM analysis belongs here too.
        prior = list(meta.get("failed_papers", []))
        meta["failed_papers"] = sorted(set(prior) | set(failed_ids))
        # `attempted`, not len(pairs): papers the target stop never launched
        # were not analyzed, so they must not be counted as failures.
        errors.append(
            f"extract: {len(failed_ids)}/{attempted} analyzed paper(s) lack full-text "
            f"analysis ({', '.join(sorted(failed_ids)[:8])}); retry analysis "
            "without re-downloading once the cause is fixed"
        )
        if degraded_count:
            errors.append(
                "llm-quota: LLM quota was exhausted during extraction — "
                f"{degraded_count} paper(s) have degraded abstract-only "
                "summaries instead of full-text analysis"
            )
    elif is_llm_degraded() and insights:
        errors.append(
            "llm-degraded: LLM quota was exhausted during extraction; papers have "
            "metadata-only summaries. Retry after the quota resets for full "
            "text analysis."
        )
    return {"paper_insights": insights, "errors": errors, "run_metadata": meta}


def _usable_insight(insight: object) -> bool:
    """True only for genuinely complete full-text analyses.

    Failed/abstract-only records are honest placeholders, never occupants of
    a final slot when a complete insight is available. Delegates to the shared
    definition so selection, corpus accounting, and the canonical backfill can
    never disagree about which papers are real.
    """
    return is_usable_insight(insight)


def _has_substantive_insight(insights: list[PaperInsight]) -> bool:
    """True when at least one real full-text analysis exists.

    `if not insights` was the old guard, and a run that produced only
    abstract-level placeholders passed it — so themes/overview were synthesized
    from titles and snippets and rendered as a confident-looking page. This
    asks the real question: did anything substantive get read?
    """
    return any(_usable_insight(i) for i in insights)


def _failed_canonical_insight(paper: PaperMetadata, reason: str) -> PaperInsight:
    """Canonical papers are guaranteed visibility, but the guarantee no longer
    invents content: the slot holds a failed-status record with a labelled
    abstract fallback and the reason it is not a full analysis."""
    return build_failed_insight(
        paper,
        f"canonical guarantee ({reason}); included as an abstract-only placeholder",
        FailureCategory.UNKNOWN.value,
    )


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
        # diversity_reasons records, per paper, the actual selection force that
        # won its slot (diversity / rank_fill / top_up) so selection_reason is
        # grounded in the real pass.
        diversity_reasons: dict[str, str] = {}
        parse_pool_size, final_count = resolve_corpus_limits(
            state.get("run_mode"), state.get("profile")
        )
        selected, selected_insights = select_final_papers(
            insights,
            papers_by_id,
            final_count=final_count,
            diversity_reasons=diversity_reasons,
        )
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
                insight = _failed_canonical_insight(paper, reason)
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
        # In paper mode the query named one paper: the answer is that paper, so
        # the target is 1 and no top-up can dilute it with look-alike titles.
        target = final_count
        if len(selected) > target:
            # Canonical guarantee above can push past the cap; evict the
            # lowest-ranked non-canonical papers so the UI never shows more
            # than the mode's final count. Insights stay aligned via paper_id.
            selected = _enforce_cap(selected, target)
            keep_ids = {p.paper_id for p in selected}
            selected_insights = [i for i in selected_insights if i.paper_id in keep_ids]
        if len(selected) > 1:
            ordered = sorted(zip(selected, selected_insights), key=lambda t: _final_key(t[0]))
            selected = [p for p, _ in ordered]
            selected_insights = [i for _, i in ordered]

        # Ground why each paper made the final set from the real rank/select
        # data, then mirror it onto the insights (persists with the analysis).
        annotate_selection(selected, reasons=diversity_reasons)
        annotate_selected_insights(selected, selected_insights)
        # Selection fields are annotated after extraction, so re-save the final
        # insights to keep the DB as single source of truth. Cached-hits reuse
        # this path too (fresh extraction rows are amended in place).
        for insight in selected_insights:
            _save_analysis_only(insight)

        meta = dict(state.get("run_metadata", {}))
        meta.update({"selected_count": len(selected)})
        if len(selected) < target:
            failed = list(meta.get("failed_papers", []))
            if failed:
                reason = f"{len(failed)} paper(s) failed to parse: {', '.join(failed[:8])}"
            else:
                reason = f"only {len(insights)} paper(s) produced insights"
            errors.append(f"select: {len(selected)}/{target} papers available ({reason})")
        # Built last, from the final set: the canonical backfill and the cap
        # eviction both change which papers exist, so an earlier corpus would
        # report a count that no longer matches what the landscape can cite.
        corpus = build_corpus_context(
            state.get("run_mode"),
            selected,
            selected_insights,
            parse_pool_size=parse_pool_size,
        )
        meta["corpus_size"] = corpus.corpus_size
        meta["corpus_tier"] = corpus.tier.value
        meta["corpus_mode"] = corpus.mode.value
        return {
            "selected_papers": selected,
            "paper_insights": selected_insights,
            "corpus_context": corpus,
            "run_metadata": meta,
            "errors": errors,
        }
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*_errors(state), f"select: {exc}"]}


async def map_node(state: ResearchWorkflowState) -> dict:
    insights = state.get("paper_insights", [])
    if _is_paper_mode(state):
        # Themes and relationships describe a *set* of papers. With one paper
        # there is nothing to relate, and asking anyway spends two LLM calls to
        # manufacture a taxonomy around a single document.
        return {"themes": [], "relationships": []}
    try:
        theme_errors: list[str] = []
        rel_errors: list[str] = []
        themes, relationships = await asyncio.gather(
            detect_themes(
                insights,
                errors=theme_errors,
                max_themes=resolve_max_themes(state.get("run_mode"), state.get("profile")),
            ),
            detect_relationships(insights, errors=rel_errors),
        )
        out: dict = {"themes": themes, "relationships": relationships}
        # Both stages now return an empty set on failure instead of a
        # manufactured one, so these errors are the only signal that anything
        # was lost -- and they are what distinguishes "found nothing" from
        # "could not look".
        errs = [
            *[f"map/themes: {e}" for e in theme_errors],
            *[f"map/relationships: {e}" for e in rel_errors],
        ]
        if errs:
            out["errors"] = [*_errors(state), *errs]
        return out
    except Exception as exc:  # noqa: BLE001
        # An exception here takes out both stages at once, and it is recorded
        # against BOTH prefixes. A bare "map: ..." matched neither
        # map/themes nor map/relationships, so landscape_node read it as two
        # clean stages and reported the run complete with zero themes and zero
        # relationships -- the exact silent facade this pipeline must not ship.
        detail = f"{type(exc).__name__}: {exc}"
        return {
            "errors": [
                *_errors(state),
                f"map/themes: mapping stage failed, no themes were produced ({detail})",
                f"map/relationships: mapping stage failed, no relationships were produced ({detail})",
            ]
        }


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


def _status_value(insight: object) -> str:
    status = getattr(insight, "status", None)
    value = status.value if isinstance(status, PaperAnalysisStatus) else status
    return value or ""


def _complete_fulltext(insight: object) -> bool:
    return (
        _status_value(insight) == PaperAnalysisStatus.ANALYSIS_COMPLETE.value
        and getattr(insight, "source_scope", "full_text") == "full_text"
    )


async def landscape_node(state: ResearchWorkflowState) -> dict:
    """Finalize the landscape AND report honest run truth.

    The graph-level ``status`` stays "completed" (the pipeline ran to the
    end — the API contract depends on it), but ``overall`` + ``pipeline_status``
    say what actually succeeded: COMPLETE only when every selected paper has
    a validated full-text analysis and mapping stages succeeded.
    """
    try:
        insights = state.get("paper_insights", [])
        selected = state.get("selected_papers", [])
        themes = state.get("themes", [])
        relationships = state.get("relationships", [])
        errors = _errors(state)
        # Nothing was actually read. Synthesizing an overview from titles and
        # snippets is how a nonsense query ("Nitya") produced a confident-looking
        # AI-agent landscape with no papers behind it. Skip the synthesis and
        # report the failure honestly, naming the queries that were tried.
        substantive = _has_substantive_insight(insights)
        searched = state.get("expanded_queries", []) or [state.get("topic", "")]
        if not substantive:
            errors = [
                *errors,
                (
                    "landscape: no paper analysis cleared the relevance bar for "
                    f"{state.get('topic', '')!r}; tried {len(searched)} search "
                    f"quer{'y' if len(searched) == 1 else 'ies'}"
                ),
            ]
            topic_overview = None
        else:
            # The corpus context carries the sample size and mode, so the
            # overview can state what it is based on and refuse synthesis when
            # there is only one source. Claim-level losses are collected here
            # rather than logged, so the UI can explain a thin overview.
            claim_errors: list[str] = []
            topic_overview = await generate_topic_overview(
                state.get("topic", ""),
                insights,
                themes,
                relationships,
                state.get("timeline", []),
                state.get("reading_path", []),
                corpus=state.get("corpus_context"),
                errors=claim_errors,
            )
            if claim_errors:
                # Prefixed here so the run's error list stays attributable to a
                # stage, matching the map/themes and map/relationships entries.
                errors = [*errors, *(f"landscape/overview: {e}" for e in claim_errors)]
        landscape = generate_landscape(
            state.get("topic", ""),
            insights,
            themes,
            relationships,
            state.get("timeline", []),
            state.get("reading_path", []),
            topic_overview=topic_overview,
        )
        # Completeness is judged on the FINAL set, not the parse pool: lazy
        # extraction never analyzes pool papers that the target was already met
        # with, so counting every insight would report the pool's successes as
        # the landscape's and mask a shortfall in the selection.
        selected_ids = {p.paper_id for p in selected}
        complete = [
            i for i in insights if i.paper_id in selected_ids and _complete_fulltext(i)
        ]
        abstract_only = [
            i
            for i in insights
            if i.paper_id in selected_ids
            and _status_value(i) == PaperAnalysisStatus.ANALYSIS_COMPLETE.value
            and not _complete_fulltext(i)
        ]
        degraded = [
            i
            for i in insights
            if i.paper_id in selected_ids
            and _status_value(i) == PaperAnalysisStatus.ANALYSIS_DEGRADED.value
        ]
        failed = [
            i
            for i in insights
            if i.paper_id in selected_ids
            and _status_value(i) == PaperAnalysisStatus.ANALYSIS_FAILED.value
        ]
        # A run whose final set came up short of its profile target is PARTIAL,
        # never COMPLETE -- but only when the pool was big enough to have met
        # it. A pool smaller than the target means the relevance floor shrank
        # the corpus honestly, and a 3-paper landscape of 3 relevant papers is
        # a complete answer, not a failure-with-fillers.
        _, final_target = resolve_corpus_limits(state.get("run_mode"), state.get("profile"))
        pool_size = (state.get("run_metadata") or {}).get("parse_pool")
        below_target = (
            pool_size is not None
            and pool_size >= final_target
            and len(complete) < final_target
        )
        theme_errors = [e for e in errors if e.startswith("map/themes")]
        rel_errors = [e for e in errors if e.startswith("map/relationships")]
        # Claims the overview could not use, reported like any other stage
        # error: a one-sentence overview is otherwise indistinguishable from a
        # model that simply had little to say.
        overview_errors = [e for e in errors if e.startswith("landscape/overview")]

        def _stage(items: list, stage_errors: list[str]) -> str:
            # A stage that ran cleanly succeeded even when legitimately empty
            # (a single-paper landscape has no relationships); recorded
            # fallback errors are what mark partial/failed output.
            if stage_errors:
                return "partial" if items else "failed"
            return "complete"

        themes_state = _stage(themes, theme_errors)
        rels_state = _stage(relationships, rel_errors)
        # An overview that never materialized does NOT downgrade the run: the
        # templated overview line still renders, which is the contract
        # generate_topic_overview documents. What does matter is an overview
        # that came back thinner than the model offered, because that is the
        # signal that claims failed their anchors.
        overview_state = (
            "unavailable"
            if topic_overview is None
            else ("partial" if overview_errors else "complete")
        )
        # A quota-exhausted run is DEGRADED (not complete) even when some
        # papers analyzed before the limit hit — the user must never see an
        # all-clear banner for an incomplete analysis.
        analysis_degraded = bool(degraded) or is_llm_degraded()
        meta = dict(state.get("run_metadata", {}))
        if not complete:
            overall = RunStatus.FAILED
        elif (
            analysis_degraded
            or len(complete) < len(selected)
            or below_target
            or themes_state != "complete"
            or rels_state != "complete"
            # "unavailable" is excluded on purpose: the deterministic line is
            # still shown, and an LLM outage is already reported through
            # analysis_degraded.
            or overview_state == "partial"
        ):
            overall = RunStatus.PARTIAL
        else:
            overall = RunStatus.COMPLETE
        # Reproduce the exact majority cause in a machine-readable code, so a
        # PARTIAL run can say which promise it missed rather than making the
        # reader diff every pipeline_status field by hand.
        reason: str | None = None
        if not complete:
            reason = "no_usable_papers"
        elif below_target:
            reason = "corpus_below_target"
        elif analysis_degraded:
            reason = "analyses_degraded"
        elif len(complete) < len(selected):
            reason = "canonical_placeholder"
        elif themes_state != "complete":
            reason = "themes_partial"
        elif rels_state != "complete":
            reason = "relationships_partial"
        elif overview_state == "partial":
            reason = "overview_partial"
        if below_target:
            errors = [
                *errors,
                (
                    f"landscape: {len(complete)}/{final_target} final papers have "
                    f"full-text analysis (pool {pool_size}); overall=partial"
                ),
            ]
        if failed:
            analysis_stage = "failed"
        elif analysis_degraded:
            analysis_stage = "degraded"
        else:
            analysis_stage = "complete"
        pipeline_status = {
            "raw_count": meta.get("raw_count", 0),
            "candidate_count": meta.get("candidate_count", 0),
            "canonical_count": meta.get("canonical_count", 0),
            "selected_count": len(selected),
            "parsed_count": meta.get("parsed_count", 0),
            "analyses_complete": len(complete),
            "analyses_degraded": len(degraded),
            "analyses_abstract_only": len(abstract_only),
            "analyses_failed": len(failed),
            "analysis_stage": analysis_stage,
            "themes": themes_state,
            "relationships": rels_state,
            "overview": overview_state,
            "reason": reason,
            "overall": overall.value,
        }
        meta.update(
            {
                "status": "completed",
                "overall": overall.value,
                "pipeline_status": pipeline_status,
                "mode": state.get("run_mode", "field"),
            }
        )
        _attach_timings(meta)
        if not substantive:
            # The graph finished, so `status` stays "completed" (the API
            # contract depends on it) — but overall/pipeline_status say nothing
            # was found, and the queries are recorded so the UI can show what
            # was actually tried instead of a blank page.
            #
            # Return the shaped (but empty) landscape, never `{}`: callers type
            # `research_landscape` as a full Landscape with array fields, so an
            # empty object crashes anyone reading `landscape.key_papers.length`.
            meta["failure_reason"] = "no_relevant_papers"
            meta["searched_queries"] = list(searched)
            return {
                "research_landscape": landscape,
                "run_metadata": meta,
                "errors": errors,
            }
        return {"research_landscape": landscape, "run_metadata": meta, "errors": errors}
    except Exception as exc:  # noqa: BLE001
        meta = dict(state.get("run_metadata", {}))
        _attach_timings(meta)
        return {"errors": [*_errors(state), f"landscape: {exc}"], "run_metadata": meta}


def ensure_run_id(state: ResearchWorkflowState) -> dict:
    update: dict = {}
    if not state.get("run_id"):
        update["run_id"] = str(uuid.uuid4())
    # Stamped here even when the caller already supplied a run_id (the API
    # always does), because this is the one node guaranteed to run exactly once
    # at the top of every run — which is what makes it the only reliable place
    # to start the clock. record_run needs an elapsed time, and a run that
    # reported 0.0s would be indistinguishable from one measured in a hurry.
    meta = dict(state.get("run_metadata") or {})
    if "started_epoch" not in meta:
        meta["started_epoch"] = time.time()
        update["run_metadata"] = meta
    return update


def record_run_node(state: ResearchWorkflowState) -> dict:
    """Persist the run summary that ``runs`` exists to hold.

    Runs last, so the counts it reports are final. Never raises and never
    returns state: this is bookkeeping, and a run that produced a full research
    landscape must not be reported as a failure because the summary could not be
    written.

    Counting comes from ``run_metadata`` where a stage already measured it and
    from the state lists otherwise, rather than being recomputed — a count this
    node derives differently from the stage that produced it would be a second
    source of truth for the same number.
    """
    run_id = state.get("run_id")
    if not run_id:
        # Nothing to key the row on. A run without an id cannot be looked up,
        # so storing one under a generated key would create an orphan.
        return {}

    meta = dict(state.get("run_metadata") or {})
    errors = _errors(state)
    started_epoch = meta.get("started_epoch")

    # Ordered by how empty the result is, not by how many errors there are: a
    # run that found nothing relevant is a different outcome from a run that
    # found papers and could not synthesize them.
    if meta.get("no_relevant_papers"):
        status = "no_relevant_papers"
    elif any(not _is_advisory_error(e) for e in errors):
        status = "degraded"
    else:
        status = "complete"

    finished = datetime.now(UTC)
    try:
        store.record_run(
            run_id=run_id,
            topic=state.get("topic") or "",
            run_mode=state.get("run_mode"),
            status=status,
            expanded_queries=state.get("expanded_queries") or [],
            searched_queries=meta.get("searched_queries") or [],
            raw_candidate_count=int(meta.get("raw_count") or 0),
            # discover records the post-dedup count as candidate_count; the state
            # list is the same set, so this is a cross-check, not a second count.
            candidate_count=int(
                meta.get("candidate_count") or len(state.get("candidate_papers") or [])
            ),
            deduplicated_count=int(meta.get("candidate_count") or 0),
            ranked_count=len(state.get("ranked_papers") or []),
            selected_count=int(
                meta.get("selected_count") or len(state.get("selected_papers") or [])
            ),
            corpus_size=meta.get("corpus_size"),
            corpus_tier=meta.get("corpus_tier"),
            failed_papers=meta.get("failed_papers") or [],
            llm_calls=store.count_llm_calls(run_id),
            failure_reason=meta.get("failure_reason"),
            errors=errors,
            started_at=(
                datetime.fromtimestamp(started_epoch, UTC) if started_epoch else None
            ),
            finished_at=finished,
            processing_time_seconds=(
                max(0.0, finished.timestamp() - started_epoch) if started_epoch else 0.0
            ),
        )
    except Exception as exc:  # noqa: BLE001
        # The guarantee is enforced here, not just promised in the docstring: a
        # store fault at the end of a successful run must not turn that run into
        # a failure and lose the landscape the user came for.
        _log.warning("run summary not recorded for %s: %s", run_id, exc)
    return {}
