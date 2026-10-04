"""DB-backed cache for LLM analysis results.

Cache key = sha256 of (task | paper_id | paper content hash | prompt version |
schema version | model | provider | scope/deep). The DB table ``llm_result_cache``
is the single source of truth for cached *results*; the on-disk parsed-text
cache (``data/parsed``) is a separate migration-friendly *input* cache and is
never a second home for analyses. A stored analysis is reused only when EVERY
factor matches — bumping the prompt/schema version, editing a paper (new
content hash), or switching model/provider forces a fresh call.
"""

from __future__ import annotations

import logging

from research_agent.models.schemas import PaperAnalysisStatus, PaperInsight
from research_agent.storage import db as store

_log = logging.getLogger(__name__)


def analysis_cache_key(
    paper_id: str,
    content_hash: str | None,
    *,
    model: str | None,
    provider: str | None,
    scope: str = "full_text",
    deep_pass: bool = False,
) -> str:
    return store.result_cache_key(
        "extract",
        paper_id=paper_id,
        content_hash=content_hash,
        model=model,
        provider=provider,
        prompt_version=store.ANALYSIS_PROMPT_VERSION,
        schema_version=store.ANALYSIS_SCHEMA_VERSION,
        extra=f"scope={scope};deep={deep_pass}",
    )


def load_cached_insight(cache_key: str) -> PaperInsight | None:
    """Return a stored COMPLETE insight for the key, or None (miss/stale)."""
    cached = store.get_cached_result(cache_key)
    if cached is None:
        return None
    try:
        insight = PaperInsight.model_validate(cached)
    except Exception as exc:  # noqa: BLE001
        _log.warning("cached extraction unparsable; ignoring: %s", exc)
        return None
    if insight.status != PaperAnalysisStatus.ANALYSIS_COMPLETE:
        return None
    return insight


def store_cached_insight(cache_key: str, insight: PaperInsight) -> None:
    """Persist a complete full-text insight under its producing provenance."""
    store.store_cached_result(
        cache_key,
        task="extract",
        result=insight.model_dump(mode="json"),
        paper_id=insight.paper_id,
        model=insight.model,
        provider=insight.provider,
    )