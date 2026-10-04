"""Unit tests for structured architecture components (Phase 3)."""

import pytest

from research_agent.extraction.analysis_cache import (
    analysis_cache_key,
    load_cached_insight,
    store_cached_insight,
)
from research_agent.extraction.paper_extractor import (
    _build_insight,
    _drop_unverified_evidence,
    _parse_components,
    validate_insights,
)
from research_agent.models.schemas import (
    ArchitectureComponent,
    ArchitectureTypology,
    PaperInsight,
    PaperMetadata,
)
from research_agent.storage import db as store


@pytest.fixture(autouse=True)
def _tmp_db(tmp_path, monkeypatch):
    from research_agent.config.settings import settings

    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    store.init_db()


def _paper(paper_id="p1", title="T") -> PaperMetadata:
    return PaperMetadata(
        paper_id=paper_id,
        title=title,
        authors=["A"],
        abstract="abstract",
        published_date="2024-01-15",
    )


def test_parse_components_basic():
    raw = [
        {
            "name": "Multi-head self-attention",
            "typology": "attention",
            "role": "relates all token pairs",
            "description": "Attention over the sequence.",
            "quote": "multi-head self-attention",
            "section": "3.2",
            "page": 4,
        },
        {"name": "Feed-forward", "typology": "feedforward", "role": "MLP", "description": "FF blocks."},
        {"name": "Ghost", "typology": "definitely-not-a-type"},
        {"name": "   ", "typology": "encoder"},
    ]
    components = _parse_components(raw)
    names = {c.name for c in components}
    assert names == {"Multi-head self-attention", "Feed-forward", "Ghost"}
    by_name = {c.name: c for c in components}
    assert by_name["Multi-head self-attention"].typology == ArchitectureTypology.ATTENTION
    assert by_name["Multi-head self-attention"].page == 4
    assert by_name["Multi-head self-attention"].quote == "multi-head self-attention"
    assert by_name["Ghost"].typology == ArchitectureTypology.OTHER


def test_parse_components_not_a_list():
    assert _parse_components(None) == []
    assert _parse_components({"name": "x"}) == []
    assert _parse_components("nope") == []


def test_parse_components_caps_at_eight():
    raw = [{"name": f"c{i}", "typology": "encoder"} for i in range(20)]
    assert len(_parse_components(raw)) == 8


def test_build_insight_includes_components():
    paper = _paper()
    provenance = {"model": "m", "provider": "groq"}
    result = {
        "problem": "p",
        "research_question": "q",
        "key_idea": "i",
        "method": "m",
        "architecture": "a",
        "paper_role": "core_method",
        "evidence": [],
        "architecture_components": [{"name": "Block", "typology": "attention", "role": "r"}],
    }
    insight = _build_insight(paper, result, provenance, scope="full_text")
    assert len(insight.architecture_components) == 1
    assert insight.architecture_components[0].name == "Block"


def test_validate_rejects_unverified_component_quote():
    insight = _build_insight(
        _paper(),
        {
            "problem": "p",
            "research_question": "q",
            "key_idea": "i",
            "method": "m",
            "architecture": "a",
            "evidence": [],
        },
        {},
        scope="full_text",
    )
    insight.architecture_components = [
        ArchitectureComponent(name="Block", typology=ArchitectureTypology.ATTENTION, quote="made up")
    ]
    problems = validate_insights(insight, source_text="The real text is different.")
    assert any(p.startswith("Unverified architecture quote") for p in problems)


def _insight_with_component(quote: str | None = None) -> PaperInsight:
    insight = _build_insight(
        _paper(),
        {
            "problem": "p",
            "research_question": "q",
            "key_idea": "i",
            "method": "m",
            "architecture": "a",
            "evidence": [{"claim": "The model uses blocks.", "quote": "stacks blocks and works"}],
        },
        {},
        scope="full_text",
    )
    insight.architecture_components = [
        ArchitectureComponent(
            name="Block",
            typology=ArchitectureTypology.ATTENTION,
            role="refines tokens",
            quote=quote or "stacks blocks",
        )
    ]
    return insight


def test_validate_accepts_verified_component_quote():
    insight = _insight_with_component("stacks blocks")
    assert validate_insights(insight, source_text="The model stacks blocks and works.") == []


def test_prune_clears_unverified_component_quote_but_keeps_component():
    insight = _insight_with_component("not in the text")
    pruned = _drop_unverified_evidence(insight, source_text="The model stacks blocks and works.")
    assert len(pruned.architecture_components) == 1
    assert pruned.architecture_components[0].quote is None
    assert validate_insights(pruned, source_text="The model stacks blocks and works.") == []


def test_storage_round_trip_preserves_components(tmp_path):
    insights_original = _build_insight(
        _paper(),
        {
            "problem": "p",
            "research_question": "q",
            "key_idea": "i",
            "method": "m",
            "architecture": "a",
            "evidence": [{"claim": "A claim.", "quote": "a claim"}],
            "architecture_components": [{"name": "Block", "typology": "attention", "role": "r"}],
            "paper_role": "core_method",
        },
        {"model": "m", "provider": "groq"},
        scope="full_text",
    )
    with store.session_scope() as session:
        store.save_analysis(session, insights_original)
    with store.session_scope() as session:
        loaded = store.load_analysis(session, "p1")
    assert loaded is not None
    assert len(loaded.architecture_components) == 1
    assert loaded.architecture_components[0].name == "Block"
    assert loaded.architecture_components[0].typology == ArchitectureTypology.ATTENTION
    assert loaded.evidence[0].claim == "A claim."


def test_load_analysis_missing_components_column_defaults_empty(tmp_path, tmp_path2=None):
    """A row written without the column (older generation) loads as []. """
    with store.session_scope() as session:
        raw = store.PaperInsightModel(paper_id="old", title="Old")
        session.add(raw)
    with store.session_scope() as session:
        loaded = store.load_analysis(session, "old")
    assert loaded is not None
    assert loaded.architecture_components == []


def test_cache_round_trip_includes_components():
    insight = _build_insight(
        _paper(paper_id="1706.03762"),
        {
            "problem": "p",
            "research_question": "q",
            "key_idea": "i",
            "method": "m",
            "architecture": "a",
            "evidence": [],
            "architecture_components": [{"name": "Block", "typology": "encoder", "role": "r"}],
        },
        {"model": "gpt-oss-120b", "provider": "groq"},
        scope="full_text",
    )
    key = analysis_cache_key(
        "1706.03762",
        "abc",
        model="gpt-oss-120b",
        provider="groq",
    )
    assert load_cached_insight(key) is None
    store_cached_insight(key, insight)
    cached = load_cached_insight(key)
    assert cached is not None
    assert len(cached.architecture_components) == 1
    assert cached.architecture_components[0].name == "Block"