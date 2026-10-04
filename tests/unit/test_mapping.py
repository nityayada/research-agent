"""Unit tests for theme and relationship detection."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from research_agent.mapping import theme_relationship as tr
from research_agent.mapping.theme_relationship import (
    MAX_RELATIONSHIPS,
    MAX_THEMES,
    detect_relationships,
    detect_themes,
    validate_relationships,
    validate_themes,
)
from research_agent.models.schemas import PaperInsight, PaperRole


def make_insight(
    paper_id: str,
    research_area: list[str] | None = None,
    paper_role: str = "core_method",
    *,
    year: int | None = None,
    key_idea: str = "",
    method: str = "",
    related_concepts: list[str] | None = None,
) -> PaperInsight:
    return PaperInsight(
        paper_id=paper_id,
        title=f"Paper {paper_id}",
        year=year,
        key_idea=key_idea,
        method=method,
        research_area=research_area or ["test"],
        related_concepts=related_concepts or [],
        paper_role=PaperRole(paper_role),
    )


def _mapping_schemas():
    """The schemas each stage actually sends, read off the live call."""
    router = AsyncMock()
    router.complete_json = AsyncMock(
        return_value=([], {"provider": "groq", "model": "m", "attempts": 1})
    )
    with patch("research_agent.mapping.theme_relationship.get_router", return_value=router):
        insights = [make_insight("1"), make_insight("2")]
        asyncio.run(detect_themes(insights))
        asyncio.run(detect_relationships(insights))
    calls = router.complete_json.await_args_list
    return (
        calls[0].kwargs["response_schema"],
        calls[1].kwargs["response_schema"],
    )


def _router_returning(result):
    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(
        return_value=(result, {"provider": "groq", "model": "m", "attempts": 1})
    )
    return mock_router


# --------------------------------------------------------------------------
# Theme validation
# --------------------------------------------------------------------------


def test_theme_naming_papers_outside_the_corpus_is_dropped():
    # A theme is a claim about these papers. Naming one that is not in the run
    # makes it unfalsifiable, so it is discarded rather than shown.
    themes, problems = validate_themes(
        [
            {"theme": "Retrieval", "description": "d", "papers": ["1", "ghost"], "concepts": []},
            {"theme": "Hallucinated", "description": "d", "papers": ["ghost"], "concepts": []},
        ],
        {"1", "2"},
    )
    assert [t.theme for t in themes] == ["Retrieval"]
    assert themes[0].papers == ["1"]
    assert any("not in the corpus" in p for p in problems)


def test_theme_with_no_real_papers_is_dropped():
    themes, problems = validate_themes(
        [{"theme": "X", "description": "d", "papers": [], "concepts": []}], {"1"}
    )
    assert themes == []
    assert problems


def test_theme_without_a_name_is_dropped():
    themes, _ = validate_themes(
        [{"theme": "   ", "description": "d", "papers": ["1"], "concepts": []}], {"1"}
    )
    assert themes == []


def test_single_paper_theme_is_allowed():
    """A one-paper theme is legitimate when that paper is the main work in a
    niche area; only the old fallback's one-theme-per-paper sprawl was wrong."""
    themes, problems = validate_themes(
        [{"theme": "Sparse Attention", "description": "d", "papers": ["1"], "concepts": []}],
        {"1", "2"},
    )
    assert [t.theme for t in themes] == ["Sparse Attention"]
    assert problems == []


def test_duplicate_theme_names_are_collapsed():
    themes, _ = validate_themes(
        [
            {"theme": "RAG", "description": "a", "papers": ["1"], "concepts": []},
            {"theme": "rag", "description": "b", "papers": ["2"], "concepts": []},
        ],
        {"1", "2"},
    )
    assert len(themes) == 1


def test_theme_count_is_capped():
    rows = [
        {"theme": f"T{i}", "description": "d", "papers": ["1"], "concepts": []}
        for i in range(MAX_THEMES + 4)
    ]
    themes, problems = validate_themes(rows, {"1"})
    assert len(themes) == MAX_THEMES
    assert any("capped" in p for p in problems)


def test_theme_validator_ignores_non_list_input():
    assert validate_themes("nope", {"1"}) == ([], [])


@pytest.mark.asyncio
async def test_detect_themes():
    insights = [
        make_insight("1", ["RAG"], "core_method"),
        make_insight("2", ["RAG"], "major_improvement"),
    ]

    mock_result = [
        {
            "theme": "Retrieval Quality",
            "description": "Papers about retrieval",
            "papers": ["1", "2"],
            "concepts": ["retrieval"],
        }
    ]

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(
        return_value=(mock_result, {"provider": "groq", "model": "m", "attempts": 1})
    )

    with patch("research_agent.mapping.theme_relationship.get_router", return_value=mock_router):
        themes = await detect_themes(insights)

    assert len(themes) == 1
    assert themes[0].theme == "Retrieval Quality"
    assert "1" in themes[0].papers


@pytest.mark.asyncio
async def test_detect_themes_returns_nothing_on_llm_failure():
    """No fallback. The old one regrouped papers by research_area, producing a
    taxonomy shaped exactly like a finding but containing nothing that was not
    already in the input -- so a quota error looked like a result."""
    insights = [make_insight("1", ["RAG"])]

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(side_effect=Exception("LLM failed"))

    with patch("research_agent.mapping.theme_relationship.get_router", return_value=mock_router):
        errors: list[str] = []
        themes = await detect_themes(insights, errors=errors)

    assert themes == []
    # The reason must be recorded, or the UI shows an empty field with no cause.
    assert any("LLM failed" in e for e in errors)


@pytest.mark.asyncio
async def test_detect_themes_returns_nothing_on_empty_result():
    insights = [make_insight("1", ["RAG"]), make_insight("2", ["RAG"])]

    with patch(
        "research_agent.mapping.theme_relationship.get_router",
        return_value=_router_returning([]),
    ):
        errors: list[str] = []
        themes = await detect_themes(insights, errors=errors)

    assert themes == []
    assert any("no usable themes" in e for e in errors)


@pytest.mark.asyncio
async def test_detect_themes_records_what_it_discarded():
    """Every dropped theme is named in the error list, so a thin landscape is
    explainable rather than just thin."""
    insights = [make_insight("1", ["RAG"])]

    with patch(
        "research_agent.mapping.theme_relationship.get_router",
        return_value=_router_returning(
            [{"theme": "Invented", "description": "d", "papers": ["nope"], "concepts": []}]
        ),
    ):
        errors: list[str] = []
        themes = await detect_themes(insights, errors=errors)

    assert themes == []
    assert any("Invented" in e for e in errors)


@pytest.mark.asyncio
async def test_detect_relationships_grounds_a_claimed_edge():
    insights = [
        make_insight("1", ["RAG"], year=2020, method="dense passage retrieval"),
        make_insight("2", ["RAG"], year=2021, method="reranking with a cross encoder"),
    ]

    mock_result = [
        {
            "source": "1",
            "relation": "improves",
            "target": "2",
            "confidence": 0.9,
            "evidence": [
                {
                    "paper_id": "2",
                    "quote": "reranking with a cross encoder",
                    "claim": "adds a cross-encoder reranker",
                }
            ],
        }
    ]

    with patch(
        "research_agent.mapping.theme_relationship.get_router",
        return_value=_router_returning(mock_result),
    ):
        rels = await detect_relationships(insights)

    assert len(rels) == 1
    assert rels[0].source == "1"
    assert rels[0].relation == "improves"
    assert rels[0].target == "2"
    assert rels[0].is_grounded is True
    # years come from the papers, so the edge can be read as history
    assert (rels[0].source_year, rels[0].target_year) == (2020, 2021)


def test_model_reported_confidence_is_not_trusted():
    """A self-reported 1.0 with nothing behind it is the exact thing this stage
    must not emit, so confidence is recomputed from the basis."""
    insights = [
        make_insight("1", ["RAG"], year=2020, method="dense retrieval"),
        make_insight("2", ["RAG"], year=2021, method="cross-encoder reranking"),
    ]
    rels, _ = validate_relationships(
        [
            {
                "source": "1",
                "relation": "improves",
                "target": "2",
                "confidence": 1.0,
                "evidence": [
                    {"paper_id": "2", "quote": "cross-encoder reranking", "claim": "c"}
                ],
            }
        ],
        insights,
    )
    assert rels[0].confidence == 0.7  # QUOTED, not the asserted 1.0


def test_unevidenced_edge_survives_only_as_inferred():
    """Kept, because the shape of the field is still worth showing, but marked
    and scored so it cannot be read as established."""
    insights = [
        make_insight("1", ["RAG"], year=2020),
        make_insight("2", ["RAG"], year=2021),
    ]
    rels, _ = validate_relationships(
        [{"source": "1", "relation": "improves", "target": "2", "evidence": []}], insights
    )
    assert len(rels) == 1
    assert rels[0].is_grounded is False
    assert rels[0].confidence == 0.2
    assert rels[0].evidence == []


def test_evidence_span_absent_from_the_named_paper_is_discarded():
    """A relationship is the easiest claim here to invent: the pair is always
    plausible and neither paper has to say so. A span that is not in the paper
    it is attributed to is exactly that invention."""
    insights = [
        make_insight("1", ["RAG"], year=2020, method="dense retrieval"),
        make_insight("2", ["RAG"], year=2021, method="cross-encoder reranking"),
    ]
    rels, problems = validate_relationships(
        [
            {
                "source": "1",
                "relation": "improves",
                "target": "2",
                "evidence": [
                    {"paper_id": "2", "quote": "a span from no paper at all", "claim": "c"}
                ],
            }
        ],
        insights,
    )
    assert rels[0].evidence == []
    assert rels[0].is_grounded is False
    assert any("not found in 2" in p for p in problems)


def test_evidence_must_name_one_of_the_two_papers():
    """Citing a third paper proves nothing about the pair it is attached to."""
    insights = [
        make_insight("1", ["RAG"], year=2020, method="dense retrieval"),
        make_insight("2", ["RAG"], year=2021, method="cross-encoder reranking"),
        make_insight("3", ["RAG"], year=2019, method="sparse retrieval"),
    ]
    rels, problems = validate_relationships(
        [
            {
                "source": "1",
                "relation": "improves",
                "target": "2",
                "evidence": [{"paper_id": "3", "quote": "sparse retrieval", "claim": "c"}],
            }
        ],
        insights,
    )
    assert rels[0].evidence == []
    assert any("not one of its two papers" in p for p in problems)


def test_evidence_is_attributed_to_the_paper_it_was_verified_against():
    insights = [
        make_insight("1", ["RAG"], year=2020, method="dense retrieval"),
        make_insight("2", ["RAG"], year=2021, method="cross-encoder reranking"),
    ]
    rels, _ = validate_relationships(
        [
            {
                "source": "1",
                "relation": "improves",
                "target": "2",
                "evidence": [
                    {"paper_id": "1", "quote": "dense retrieval", "claim": "from paper 1"}
                ],
            }
        ],
        insights,
    )
    assert rels[0].evidence[0].source_paper_id == "1"
    # the old parse left this unset, so an evidence item could not be traced
    assert rels[0].evidence[0].source_type.value == "full_text"


def test_edge_pointing_backwards_in_time_is_dropped():
    """A 2021 paper cannot improve a 2020 one. The edge is a fabricated
    lineage, and dating is exactly what makes it checkable."""
    insights = [
        make_insight("1", ["RAG"], year=2021, method="dense retrieval"),
        make_insight("2", ["RAG"], year=2020, method="cross-encoder reranking"),
    ]
    rels, problems = validate_relationships(
        [{"source": "1", "relation": "improves", "target": "2", "evidence": []}], insights
    )
    assert rels == []
    assert any("cannot be an earlier work" in p for p in problems)


def test_backwards_edge_is_allowed_for_symmetric_relations():
    """'compares_with' has no direction in time, so the check must not fire."""
    insights = [
        make_insight("1", ["RAG"], year=2021, method="dense retrieval"),
        make_insight("2", ["RAG"], year=2020, method="cross-encoder reranking"),
    ]
    rels, problems = validate_relationships(
        [{"source": "1", "relation": "compares_with", "target": "2", "evidence": []}], insights
    )
    assert len(rels) == 1
    assert problems == []


def test_relationship_to_a_paper_outside_the_corpus_is_dropped():
    insights = [make_insight("1", ["RAG"]), make_insight("2", ["RAG"])]
    rels, problems = validate_relationships(
        [{"source": "1", "relation": "extends", "target": "ghost", "evidence": []}], insights
    )
    assert rels == []
    assert any("not in the corpus" in p for p in problems)


def test_self_referential_relationship_is_dropped():
    insights = [make_insight("1", ["RAG"])]
    rels, problems = validate_relationships(
        [{"source": "1", "relation": "extends", "target": "1", "evidence": []}], insights
    )
    assert rels == []
    assert any("self-referential" in p for p in problems)


def test_unknown_relation_is_dropped():
    insights = [make_insight("1", ["RAG"]), make_insight("2", ["RAG"])]
    rels, problems = validate_relationships(
        [{"source": "1", "relation": "inspires", "target": "2", "evidence": []}], insights
    )
    assert rels == []
    assert any("not one of" in p for p in problems)


def test_unrelated_pair_with_no_evidence_is_dropped_entirely():
    """The old all-pairs fallback emitted an edge between any two papers
    sharing an area. With no textual support and no shared label at all, this is
    that same guess, so it goes rather than being shown as inference."""
    insights = [
        make_insight("1", ["NLP"], related_concepts=["attention"]),
        make_insight("2", ["Vision"], related_concepts=["convolution"]),
    ]
    rels, problems = validate_relationships(
        [{"source": "1", "relation": "builds_on", "target": "2", "evidence": []}], insights
    )
    assert rels == []
    assert any("no shared concept" in p for p in problems)


def test_shared_concept_alone_keeps_an_unevidenced_edge():
    """The bar for an unevidenced edge is one concrete shared label -- something
    the extraction actually recorded, not just co-membership in the run."""
    insights = [
        make_insight("1", ["NLP"], related_concepts=["attention"]),
        make_insight("2", ["Vision"], related_concepts=["attention"]),
    ]
    rels, _ = validate_relationships(
        [{"source": "1", "relation": "builds_on", "target": "2", "evidence": []}], insights
    )
    assert len(rels) == 1
    assert rels[0].is_grounded is False


def test_explicit_reference_evidence_outranks_a_merely_quoted_span():
    insights = [
        make_insight("1", ["RAG"], year=2020, method="dense retrieval"),
        make_insight("2", ["RAG"], year=2021, method="cross-encoder reranking"),
    ]
    rels, _ = validate_relationships(
        [
            {
                "source": "1",
                "relation": "improves",
                "target": "2",
                "evidence": [
                    {
                        "paper_id": "2",
                        "quote": "cross-encoder reranking",
                        "claim": "c",
                        "kind": "explicit_reference",
                    }
                ],
            }
        ],
        insights,
    )
    assert rels[0].basis.value == "stated"
    assert rels[0].confidence == 0.9


def test_duplicate_relationships_are_collapsed():
    insights = [
        make_insight("1", ["RAG"], method="dense retrieval"),
        make_insight("2", ["RAG"], method="cross-encoder reranking"),
    ]
    row = {
        "source": "1",
        "relation": "improves",
        "target": "2",
        "evidence": [{"paper_id": "2", "quote": "cross-encoder reranking", "claim": "c"}],
    }
    rels, _ = validate_relationships([row, dict(row)], insights)
    assert len(rels) == 1


def test_relationship_count_is_capped():
    # Distinct pairs, not repeats: duplicates are collapsed before the cap is
    # applied, so repeating rows would never reach it.
    n = 8
    papers = [
        make_insight(str(i), ["RAG"], year=2000 + i, method=f"method number {i}")
        for i in range(n)
    ]
    rows = [
        {
            "source": str(i),
            "relation": "improves",
            "target": str(j),
            "evidence": [
                {"paper_id": str(j), "quote": f"method number {j}", "claim": "c"}
            ],
        }
        for i in range(n)
        for j in range(n)
        if i < j
    ]
    assert len(rows) > MAX_RELATIONSHIPS
    rels, problems = validate_relationships(rows, papers)
    assert len(rels) == MAX_RELATIONSHIPS
    assert any("capped" in p for p in problems)


def test_relationship_validator_ignores_non_list_input():
    assert validate_relationships("nope", [make_insight("1")]) == ([], [])


@pytest.mark.asyncio
async def test_detect_relationships_returns_nothing_on_llm_failure():
    """The old fallback emitted an 'addresses' edge between any two papers
    sharing a research area, with no evidence and confidence 0.5 -- a fabricated
    lineage indistinguishable from a cited one."""
    insights = [make_insight("1", ["RAG"]), make_insight("2", ["RAG"])]

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(side_effect=Exception("LLM failed"))

    with patch("research_agent.mapping.theme_relationship.get_router", return_value=mock_router):
        errors: list[str] = []
        rels = await detect_relationships(insights, errors=errors)

    assert rels == []
    assert any("LLM failed" in e for e in errors)


@pytest.mark.asyncio
async def test_detect_themes_empty():
    themes = await detect_themes([])
    assert themes == []


@pytest.mark.asyncio
async def test_detect_relationships_empty():
    rels = await detect_relationships([])
    assert rels == []


@pytest.mark.asyncio
async def test_detect_relationships_skips_non_dict_entries():
    """A stray string element in the relationships array must not crash the
    parser (it crashed with `'str' object has no attribute 'get'`)."""
    insights = [
        make_insight("1", ["RAG"]),
        make_insight("2", ["RAG"]),
    ]

    mock_result = [
        "this is not a relationship object",
        {
            "source": "1",
            "relation": "builds_on",
            "target": "2",
            "confidence": 0.8,
            "evidence": [],
        },
    ]

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(
        return_value=(mock_result, {"provider": "groq", "model": "m", "attempts": 1})
    )

    with patch("research_agent.mapping.theme_relationship.get_router", return_value=mock_router):
        rels = await detect_relationships(insights, errors=[])

    assert len(rels) == 1
    assert rels[0].source == "1"
    assert rels[0].relation == "builds_on"


# --------------------------------------------------------------------------
# Extracted-field shape: a live run caught the mapping stage dying on a
# list[str] field that was being concatenated as a string.
# --------------------------------------------------------------------------


def test_paper_blob_handles_both_string_and_list_fields():
    """key_idea is a str and main_contribution is list[str]. Joining the parts
    with a raw field of either shape raises "sequence item N: expected str
    instance, list found" and kills the whole mapping stage, so both must
    flatten into the searchable blob."""
    from research_agent.mapping.theme_relationship import _paper_blob

    insight = make_insight("a")
    insight.main_contribution = ["A dual-encoder retriever", "It beats BM25"]
    blob = _paper_blob(insight)
    assert "a dual-encoder retriever" in blob
    assert "it beats bm25" in blob
    # the plain-string fields still land
    assert insight.key_idea.lower() in blob


def test_relationship_evidence_can_be_matched_against_main_contribution():
    """The blob is the only surface relationship evidence is checked against, so
    a span the extractor put in main_contribution has to be findable there."""
    from research_agent.mapping.theme_relationship import validate_relationships

    insight = make_insight("a", year=2020)
    insight.main_contribution = ["Uses a shared bilinear scoring matrix"]
    insight_b = make_insight("b", year=2024)
    kept, problems = validate_relationships(
        [
            {
                "source": "a",
                "relation": "builds_on",
                "target": "b",
                "evidence": ["a shared bilinear scoring matrix"],
            }
        ],
        [insight, insight_b],
    )
    assert kept, problems
    assert not any("stage" in p for p in problems)


def test_a_paper_with_populated_list_fields_does_not_break_mapping():
    """End-to-end guard: detect_themes/validate_themes must survive the field
    shapes a real extraction actually produces."""
    from research_agent.mapping.theme_relationship import validate_themes

    insight = make_insight("a")
    insight.main_contribution = ["A dual-encoder retriever"]
    insight.limitations = ["Needs a GPU"]
    insight.assumptions = ["Queries are short"]
    insight.research_area = ["Information Retrieval"]
    insight.related_concepts = ["dual encoder"]
    kept, problems = validate_themes(
        [
            {
                "theme": "Dense retrieval",
                "description": "Retrieval with learned encoders",
                "papers": ["a"],
                "concepts": ["dual encoder"],
            }
        ],
        {"a"},
    )
    assert kept, problems
    # the blob the validator just built is what made this survive
    from research_agent.mapping.theme_relationship import _paper_blob

    assert "dual-encoder retriever" in _paper_blob(insight)


# --------------------------------------------------------------------------
# Model output shapes
#
# Both stages declare a top-level array schema, but the models on the chain do
# not honour it: captured from live calls, gpt-oss-120b returned a bare object
# where the schema said array, and wrapped the array in {"items": []}. Every
# call reported success, so a validator that only accepted a list silently
# emptied the themes and relationships of an otherwise healthy run.
# --------------------------------------------------------------------------


def test_a_wrapped_array_is_not_discarded():
    wrapped = {
        "items": [
            {"theme": "Retrieval", "description": "d", "papers": ["1"], "concepts": []},
            {"theme": "Agents", "description": "d", "papers": ["2"], "concepts": []},
        ]
    }
    themes, problems = validate_themes(wrapped, {"1", "2"})
    assert [t.theme for t in themes] == ["Retrieval", "Agents"]
    assert problems == []


def test_a_single_unwrapped_object_is_accepted_as_one_row():
    # Observed verbatim from gpt-oss-120b on the themes prompt.
    single = {
        "theme": "Agentic Retrieval and Evaluation",
        "description": "d",
        "papers": ["1", "2"],
        "concepts": ["agentic rag"],
    }
    themes, problems = validate_themes(single, {"1", "2"})
    assert [t.theme for t in themes] == ["Agentic Retrieval and Evaluation"]
    assert themes[0].papers == ["1", "2"]
    assert problems == []


def test_a_wrapped_empty_array_is_still_empty():
    themes, problems = validate_themes({"items": []}, {"1", "2"})
    assert themes == []
    assert problems == []


def test_a_wrapper_named_after_the_stage_is_understood():
    assert validate_themes(
        {"themes": [{"theme": "T", "description": "d", "papers": ["1"], "concepts": []}]},
        {"1"},
    )[0][0].theme == "T"
    insights = [make_insight("1", year=2024), make_insight("2", year=2025)]
    rels, _ = validate_relationships(
        {"relationships": [{"source": "1", "relation": "extends", "target": "2"}]},
        insights,
    )
    assert [(r.source, r.relation, r.target) for r in rels] == [("1", "extends", "2")]


def test_field_aliases_do_not_bypass_validation():
    """Aliases recover a renamed field; they must not admit an invalid claim."""
    insights = [make_insight("1", year=2024), make_insight("2", year=2025)]
    # "from"/"to" are read, so this pair survives...
    rels, _ = validate_relationships(
        [{"from": "1", "type": "extends", "to": "2"}], insights
    )
    assert [(r.source, r.relation, r.target) for r in rels] == [("1", "extends", "2")]

    # ...but a renamed field cannot smuggle in an unknown endpoint or relation.
    rels, problems = validate_relationships(
        [{"from": "1", "type": "extends", "to": "ghost"}], insights
    )
    assert rels == []
    assert any("not in the corpus" in p for p in problems)
    rels, problems = validate_relationships(
        [{"from": "1", "type": "invented", "to": "2"}], insights
    )
    assert rels == []
    assert any("is not one of" in p for p in problems)


def test_a_theme_returned_under_name_is_kept_but_still_needs_a_real_paper():
    themes, _ = validate_themes(
        [{"name": "Retrieval", "description": "d", "papers": ["1"], "concepts": []}], {"1"}
    )
    assert [t.theme for t in themes] == ["Retrieval"]
    themes, problems = validate_themes(
        [{"name": "Retrieval", "description": "d", "papers": ["ghost"], "concepts": []}], {"1"}
    )
    assert themes == []
    assert any("no supporting paper" in p for p in problems)


def test_a_nameless_theme_reports_the_keys_that_came_back():
    _themes, problems = validate_themes([{"label": "x", "papers": ["1"]}], {"1"})
    assert any("keys returned" in p and "label" in p for p in problems)


def test_non_dict_rows_are_skipped_not_fatal():
    assert validate_themes(["a string", None, 3], {"1"})[0] == []
    insights = [make_insight("1"), make_insight("2")]
    assert validate_relationships(["x", None], insights)[0] == []


def test_the_mapping_schemas_are_objects_wrapping_a_named_array():
    """Same invariant as the overview: no bare top-level array schema.

    With a bare array the chain returned a bare object, {"": []}, and rows with
    empty endpoints -- all discarded while the calls reported success.
    """
    themes_schema, relationships_schema = _mapping_schemas()
    for name, schema in (("themes", themes_schema), ("relationships", relationships_schema)):
        assert schema["type"] == "object", name
        assert schema["required"] == [name], name
        assert schema["properties"][name]["type"] == "array", name
    # And the prompts have to name the same envelope.
    assert '"themes"' in tr._THEME_PROMPT
    assert '"relationships"' in tr._RELATIONSHIP_PROMPT
