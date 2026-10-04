"""Unit tests for topic-overview synthesis."""

from unittest.mock import AsyncMock, patch

import pytest

from research_agent.models.schemas import (
    CorpusContext,
    CorpusPaper,
    CorpusTier,
    LandscapeMode,
    PaperInsight,
    PaperRole,
    ReadingStep,
    Relationship,
    ResearchTheme,
)
from research_agent.synthesis import topic_overview
from research_agent.synthesis.topic_overview import _build_dossier, _clip, generate_topic_overview


def make_claim(paper_id: str = "a", text: str = "A clear narrative", **kw):
    """A claim object shaped the way the model is now asked to return one."""
    claim = {
        "claim": text,
        "category": "direct_evidence",
        "aspect": "method",
        "anchors": [{"paper_id": paper_id, "field": "key_idea", "quote": "k"}],
    }
    claim.update(kw)
    return claim


def make_json_router(payload):
    """Router exposing only complete_json, which is what the claims path calls.

    A list of claims is wrapped in the ``{"claims": [...]}`` envelope the real
    response schema produces. Stubs shaped unlike the production response hid a
    bug where the envelope was never unwrapped and every claim was silently
    dropped, so the default here matches the wire format.
    """
    if isinstance(payload, list):
        payload = {"claims": payload}
    fake = AsyncMock(return_value=(payload, {}))
    return lambda: type("R", (), {"complete_json": fake})()


def make_insight(
    paper_id: str,
    year: int | None = None,
    role: PaperRole | None = None,
    problem: str = "p",
    key_idea: str = "k",
) -> PaperInsight:
    return PaperInsight(
        paper_id=paper_id,
        title=f"Paper {paper_id}",
        year=year,
        paper_role=role,
        problem=problem,
        research_question="q",
        key_idea=key_idea,
        method="m",
        architecture="a",
    )


def make_context() -> tuple[list[PaperInsight], list[ResearchTheme], list[Relationship], list, list]:
    insights = [
        make_insight("a", 2020, PaperRole.FOUNDATIONAL, problem="p-a"),
        make_insight("b", 2024, PaperRole.RECENT_DIRECTION, problem="p-b"),
    ]
    themes = [ResearchTheme(theme="Retrieval", description="desc", papers=["a", "b"], concepts=["x"])]
    rels = [Relationship(source="a", relation="builds_on", target="b", confidence=0.9)]
    timeline = [{"year": 2020, "title": "Paper a", "milestone": "m-a"}]
    path = [ReadingStep(paper_id="a", title="Paper a", reason_to_read="start here")]
    return insights, themes, rels, timeline, path


@pytest.mark.asyncio
async def test_realistic_envelope_renders_prose():
    """End-to-end over the production response shape: a valid claim inside
    {"claims": [...]} must reach the reader, and one without anchors must not."""
    insights, themes, rels, timeline, path = make_context()
    corpus = CorpusContext(
        mode=LandscapeMode.TOPIC,
        tier=CorpusTier.SYNTHESIZABLE,
        corpus_size=2,
        papers=[CorpusPaper(paper_id=i.paper_id, title=i.title) for i in insights],
    )
    errors: list[str] = []
    router = make_json_router(
        [
            make_claim("a", "Retrieval is reranked"),
            {"claim": "Floating with no support", "category": "direct_evidence", "anchors": []},
        ]
    )
    with patch("research_agent.synthesis.topic_overview.get_router", router):
        text = await generate_topic_overview(
            "retrieval", insights, themes, rels, timeline, path, corpus=corpus, errors=errors
        )
    assert text is not None
    assert "Retrieval is reranked" in text
    # the corpus size is stated, and the lead's own hedge is not treated as a defect
    assert "2 retrieved papers" in text
    # the unanchored claim is gone and named
    assert "Floating with no support" not in text
    assert any("no anchors" in e for e in errors)
    # an honest scope line passes the renderer audit
    assert not any("completeness" in e for e in errors)


def test_clip_short_text_unchanged():
    assert _clip("hello", 350) == "hello"
    assert _clip("", 350) == ""


def test_clip_long_text_uses_ellipsis():
    long = "x" * 400
    clipped = _clip(long, 350)
    assert len(clipped) == 350
    assert clipped.endswith("…")


def test_build_dossier_includes_clipped_fields():
    insights, themes, rels, timeline, path = make_context()
    long = make_insight("a", 2020, PaperRole.FOUNDATIONAL, problem="z" * 400)
    insights[0] = long
    dossier = _build_dossier("RAG", insights, themes, rels, timeline, path)

    assert "TOPIC: RAG" in dossier
    assert "problem: " + "z" * 349 + "…" in dossier
    assert "(2020, foundational)" in dossier
    assert "Retrieval: desc (2 papers concepts: x)" in dossier
    assert "2020 — Paper a: m-a" in dossier
    assert "a —builds_on→ b" in dossier
    assert "start with 'Paper a': start here" in dossier


@pytest.mark.asyncio
async def test_generate_returns_none_when_no_insights():
    result = await generate_topic_overview("RAG", [], [], [], [], [])
    assert result is None


@pytest.mark.asyncio
async def test_generate_returns_none_on_llm_error():
    class _Failing:
        async def complete_text(self, *args, **kwargs):
            raise RuntimeError("boom")

    with patch.object(
        topic_overview,
        "get_router",
        lambda: _Failing(),
    ):
        insights, themes, rels, timeline, path = make_context()
        assert await generate_topic_overview("RAG", insights, themes, rels, timeline, path) is None


@pytest.mark.asyncio
async def test_generate_renders_validated_claims():
    """The prose is assembled by the renderer, not returned by the model, so
    what the reader sees is a function of the claims that passed validation."""
    router = make_json_router([make_claim("a", "Retrieval is reranked")])
    with patch.object(topic_overview, "get_router", router):
        insights, themes, rels, timeline, path = make_context()
        result = await generate_topic_overview("RAG", insights, themes, rels, timeline, path)
    assert result is not None
    # deterministically rendered, with a citation built from the anchor
    assert "Retrieval is reranked." in result
    assert "Paper a (2020)" in result
    assert "Methods." in result


@pytest.mark.asyncio
async def test_generate_returns_none_when_no_claim_survives():
    """An unanchored claim is discarded, and an empty render returns None rather
    than falling back to the model's own text."""
    router = make_json_router([{"claim": "The field is exhausted", "category": "direct_evidence"}])
    with patch.object(topic_overview, "get_router", router):
        insights, themes, rels, timeline, path = make_context()
        errors: list[str] = []
        assert await generate_topic_overview(
            "RAG", insights, themes, rels, timeline, path, errors=errors
        ) is None
    # the specific claim and its reason are reported, not just a count
    assert any("no anchors" in e for e in errors)
    assert any("The field is exhausted" in e for e in errors)


@pytest.mark.asyncio
async def test_generate_reports_suppressed_categories():
    """Background and speculation are withheld by default, and the withholding
    is recorded rather than silent."""
    router = make_json_router(
        [
            make_claim("a", "Reranking helps"),
            make_claim("a", "This area matters a lot", category="background"),
            make_claim("a", "Likely to be solved soon", category="speculation"),
        ]
    )
    with patch.object(topic_overview, "get_router", router):
        insights, themes, rels, timeline, path = make_context()
        errors: list[str] = []
        result = await generate_topic_overview(
            "RAG", insights, themes, rels, timeline, path, errors=errors
        )
    assert "Reranking helps." in result
    assert "matters a lot" not in result
    assert "solved soon" not in result
    assert any("background" in e for e in errors)
    assert any("speculation" in e for e in errors)

@pytest.mark.asyncio
async def test_generate_refuses_abstract_only_placeholders():
    # A run that read no full text still produced insight objects, so the old
    # `if not insights` guard let the model write a confident field overview on
    # top of titles and snippets. It must refuse instead.
    from research_agent.extraction.paper_extractor import build_failed_insight
    from research_agent.models.schemas import PaperMetadata

    placeholder = build_failed_insight(
        PaperMetadata(paper_id="1", title="Paper 1", abstract="snippet"), "no pdf", "unknown"
    )
    router = make_json_router([make_claim()])
    with patch.object(topic_overview, "get_router", router):
        assert await generate_topic_overview("Nitya", [placeholder], [], [], [], []) is None
    # the model is never even asked
    router().complete_json.assert_not_awaited()


@pytest.mark.asyncio
async def test_generate_skips_abstract_only_insights_but_keeps_real_ones():
    from research_agent.extraction.paper_extractor import build_failed_insight
    from research_agent.models.schemas import PaperMetadata

    placeholder = build_failed_insight(
        PaperMetadata(paper_id="bad", title="Paper bad", abstract="snippet"), "no pdf", "unknown"
    )
    router = make_json_router([make_claim("a", "A real claim")])
    with patch.object(topic_overview, "get_router", router):
        result = await generate_topic_overview(
            "RAG", [placeholder, make_insight("a", 2020)], [], [], [], []
        )
    assert result is not None
    assert "A real claim." in result
    # The failed paper is not used as evidence for the narrative.
    messages = router().complete_json.await_args.kwargs["messages"]
    assert "Paper bad" not in messages[1]["content"]


def test_the_claim_schema_matches_the_envelope_the_validator_reads():
    """The schema must be the envelope validate_claims documents, not a bare array.

    These models do not honour a bare top-level array schema: asked for one they
    returned ``{}``, so validate_claims reported "model response is missing a
    'claims' list" while every call had reported success. Objects are enforced,
    top-level arrays are not.
    """
    schema = topic_overview._CLAIM_SCHEMA
    assert schema["type"] == "object", "a bare top-level array schema is not honoured"
    assert "claims" in schema["properties"]
    assert schema["required"] == ["claims"]
    assert schema["properties"]["claims"]["type"] == "array"
    # The prompt has to ask for the same envelope, or the model is being told to
    # do two different things at once.
    assert '"claims"' in topic_overview._PROMPT
