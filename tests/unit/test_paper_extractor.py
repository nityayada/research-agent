"""Unit tests for paper extraction."""

from unittest.mock import AsyncMock, patch

import pytest

from research_agent.extraction.paper_extractor import (
    ExtractionInvalidError,
    _extract_year,
    _metadata_insight,
    _sentences,
    build_analysis_digest,
    build_failed_insight,
    validate_insights,
)
from research_agent.models.schemas import (
    Evidence,
    PaperAnalysisStatus,
    PaperInsight,
    PaperMetadata,
    PaperRole,
)


def test_extract_year():
    assert _extract_year("2024-01-15") == 2024
    assert _extract_year("2023-06-01") == 2023
    assert _extract_year(None) is None
    assert _extract_year("") is None
    assert _extract_year("short") is None


@pytest.mark.asyncio
async def test_extract_insights():
    paper = PaperMetadata(
        paper_id="1",
        title="Test Paper",
        authors=["Author A"],
        abstract="Test abstract.",
        published_date="2024-01-15",
    )

    mock_result = {
        "problem": "The problem of retrieval in NLP.",
        "research_question": "Can retrieval augment generation?",
        "key_idea": "Augmenting LLMs with external knowledge.",
        "method": "Retrieval-augmented generation",
        "architecture": "Encoder-decoder with retriever",
        "datasets": ["WikiQA", "NQ"],
        "baselines": ["Seq2Seq", "BERT"],
        "metrics": ["F1", "EM"],
        "results": ["F1 improved by 5%"],
        "main_contribution": ["RAG framework"],
        "limitations": ["Limited to open-domain"],
        "assumptions": ["Knowledge is static"],
        "evaluation_summary": "Measured F1 on WikiQA and NQ; RAG wins.",
        "research_area": ["NLP", "Information Retrieval"],
        "related_concepts": ["retrieval", "generation"],
        "paper_role": "core_method",
        "evidence": [
            {
                "claim": "RAG improves performance.",
                "field": "results",
                "section": "Experiments",
                "page": 7,
                "chunk_id": "1:p7:0",
                "quote": "RAG improves performance",
            },
        ],
    }
    provenance = {"provider": "groq", "model": "openai/gpt-oss-120b", "attempts": 1}

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(return_value=(mock_result, provenance))

    with patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router):
        from research_agent.extraction.paper_extractor import extract_insights

        source = "Full paper text here where RAG improves performance substantially."
        insight = await extract_insights(paper, source)

    assert insight.paper_id == "1"
    assert insight.title == "Test Paper"
    assert insight.year == 2024
    assert insight.problem == "The problem of retrieval in NLP."
    assert insight.key_idea == "Augmenting LLMs with external knowledge."
    assert insight.paper_role == PaperRole.CORE_METHOD
    assert insight.status == PaperAnalysisStatus.ANALYSIS_COMPLETE
    assert insight.source_scope == "full_text"
    assert insight.model == "openai/gpt-oss-120b"
    assert insight.provider == "groq"
    assert insight.evaluation_summary.startswith("Measured F1")
    assert len(insight.evidence) == 1
    assert insight.evidence[0].claim == "RAG improves performance."
    assert insight.evidence[0].section == "Experiments"
    assert insight.evidence[0].chunk_id == "1:p7:0"
    assert insight.field_evidence["results"][0] is insight.evidence[0]


@pytest.mark.asyncio
async def test_extract_insights_raises_instead_of_faking():
    """All-models failure must raise (nodes convert it to a failed-status
    record) — the extractor never substitutes a fake insight itself."""
    from research_agent.extraction.paper_extractor import extract_insights
    from research_agent.llm.router import LLMAllModelsFailed

    paper = PaperMetadata(
        paper_id="1",
        title="Test Paper",
        authors=["Author A"],
        abstract="Test abstract.",
        published_date="2024-01-15",
    )

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(
        side_effect=LLMAllModelsFailed([{"provider": "groq", "model": "m", "category": "x"}])
    )

    with (
        patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router),
        pytest.raises(LLMAllModelsFailed),
    ):
        await extract_insights(paper, "Full paper text here.")


def _rich_abstract_paper() -> PaperMetadata:
    return PaperMetadata(
        paper_id="1",
        title="Test Paper",
        authors=["Author A"],
        abstract=(
            "Open-domain QA requires retrieving knowledge from a large corpus. "
            "We propose a retrieval-augmented generator that conditions on "
            "retrieved passages. The approach substantially improves answer "
            "accuracy and reduces hallucination."
        ),
        published_date="2024-01-15",
    )


def test_metadata_insight_derives_problem_and_key_idea():
    paper = _rich_abstract_paper()
    insight = _metadata_insight(paper)
    assert insight.is_metadata_only is True
    assert insight.paper_role is None
    assert insight.method == ""
    assert insight.architecture == ""
    # problem = opening sentences; key_idea = final sentence (never overlaps).
    assert insight.problem == (
        "Open-domain QA requires retrieving knowledge from a large corpus. "
        "We propose a retrieval-augmented generator that conditions on retrieved passages."
    )
    assert insight.key_idea == (
        "The approach substantially improves answer accuracy and reduces hallucination."
    )
    assert insight.year == 2024


def test_metadata_insight_four_plus_sentences_uses_last_two_as_key_idea():
    paper = _rich_abstract_paper()
    paper.abstract = (
        "Sentence one. Sentence two. Sentence three. Sentence four. "
        "Sentence five concludes the study with a measurable contribution."
    )
    insight = _metadata_insight(paper)
    assert insight.problem == "Sentence one. Sentence two."
    assert (
        insight.key_idea
        == "Sentence four. Sentence five concludes the study with a measurable contribution."
    )


def test_metadata_insight_short_abstract_has_no_key_idea():
    paper = _rich_abstract_paper()
    paper.abstract = "Only a single opening sentence exists."
    insight = _metadata_insight(paper)
    assert insight.problem == "Only a single opening sentence exists."
    assert insight.key_idea == ""


def test_metadata_insight_missing_abstract_falls_back_to_title():
    paper = _rich_abstract_paper()
    paper.abstract = ""
    insight = _metadata_insight(paper)
    assert insight.problem == "Test Paper"
    assert insight.key_idea == ""


def test_sentences_splitter_respects_abbreviations():
    assert _sentences("e.g. retrieval and et al. resolve it. Next one.") == [
        "e.g. retrieval and et al. resolve it.",
        "Next one.",
    ]


def test_validate_insights_pass():
    insight = PaperInsight(
        paper_id="1",
        title="Test",
        problem="The problem.",
        research_question="The question?",
        key_idea="The idea.",
        method="The method.",
        architecture="The arch.",
        evidence=[Evidence(claim="c", section="S", page=1)],
    )
    errors = validate_insights(insight)
    assert errors == []


def test_validate_insights_fail():
    insight = PaperInsight(
        paper_id="1",
        title="Test",
    )
    errors = validate_insights(insight)
    assert len(errors) >= 1


def test_insight_from_paper_metadata():
    paper = PaperMetadata(
        paper_id="1",
        title="Test Paper",
        published_date="2024-01-15",
    )
    insight = PaperInsight(
        paper_id=paper.paper_id,
        title=paper.title,
        year=2024,
    )
    assert insight.paper_id == "1"
    assert insight.year == 2024


def _digest_chunk(paper_id, section, page, order, text):
    return {
        "chunk_id": f"{paper_id}:p{page}:{order}",
        "paper_id": paper_id,
        "text": text,
        "page": page,
        "section": section,
        "order": order,
        "char_start": 0,
        "char_end": len(text),
    }


def test_build_analysis_digest_covers_whole_paper_not_just_start():
    """The digest must reach results/conclusion (the old [:3000] truncation
    never got past the introduction)."""
    chunks = [
        _digest_chunk("p", "Abstract", 1, 0, "abstract words " * 40),
        _digest_chunk("p", "Introduction", 1, 1, "intro words " * 40),
        _digest_chunk("p", "Background", 2, 2, "background words " * 40),
        _digest_chunk("p", "Model Architecture", 3, 3, "architecture words " * 40),
        _digest_chunk("p", "Experiments", 5, 4, "experiment words " * 40),
        _digest_chunk("p", "Results", 6, 5, "result words " * 40),
        _digest_chunk("p", "Conclusion", 7, 6, "conclusion words " * 40),
        _digest_chunk("p", "References", 8, 7, "reference words " * 40),
    ]
    digest = build_analysis_digest(chunks, budget_chars=4000)
    text = digest["digest"]
    assert "architecture words" in text
    assert "result words" in text
    assert "conclusion words" in text
    assert "reference words" not in text  # bibliography excluded
    assert len(text) <= 4000 + 500  # budget + one chunk of slack
    assert digest["coverage"]["Results"] == [1, 1]
    assert "References" not in digest["coverage"]


def test_build_analysis_digest_headers_cite_page_section_chunk():
    chunks = [_digest_chunk("1706.03762", "Results", 6, 4, "BLEU improved. " * 20)]
    digest = build_analysis_digest(chunks)
    assert "[p.6 | Results | 1706.03762:p6:4]" in digest["digest"]
    assert digest["chunk_ids"] == ["1706.03762:p6:4"]


def test_build_analysis_digest_empty_is_safe():
    assert build_analysis_digest([]) == {"digest": "", "chunk_ids": [], "coverage": {}}
    assert build_analysis_digest([{"no": "text"}])["digest"] == ""


@pytest.mark.asyncio
async def test_extract_insights_sends_budgeted_text_not_3000_chars():
    """The prompt must carry far more than the old 3000-char truncation."""
    paper = PaperMetadata(paper_id="1", title="T", published_date="2024-01-15")
    long_text = "content words " * 1500  # ~21000 chars
    seen: list[str] = []

    async def fake_complete_json(*args, **kwargs):
        seen.append(args[0][0]["content"])
        return (
            {
                "problem": "p",
                "research_question": "q",
                "key_idea": "k",
                "method": "m",
                "architecture": "a",
                "datasets": [],
                "baselines": [],
                "metrics": [],
                "results": [],
                "main_contribution": [],
                "limitations": [],
                "assumptions": [],
                "evaluation_summary": "",
                "research_area": [],
                "related_concepts": [],
                "paper_role": "application",
                "evidence": [
                    {
                        "claim": "c",
                        "field": "method",
                        "section": "Introduction",
                        "page": 1,
                        "chunk_id": "1:p1:0",
                        "quote": "content words",
                    }
                ],
            },
            {"provider": "groq", "model": "m", "attempts": 1},
        )

    mock_router = AsyncMock()
    mock_router.complete_json = fake_complete_json
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router):
        from research_agent.extraction.paper_extractor import extract_insights

        await extract_insights(paper, long_text)
    assert len(seen) == 1
    assert len(seen[0]) > 10000


def _valid_insight() -> PaperInsight:
    return PaperInsight(
        paper_id="1",
        title="T",
        problem="p",
        research_question="q",
        key_idea="k",
        method="m",
        architecture="a",
        evidence=[
            Evidence(
                claim="c",
                section="Results",
                page=3,
                chunk_id="1:p3:0",
                quote="real span",
                source_paper_id="1",
            )
        ],
    )


def test_validate_insights_accepts_not_reported():
    from research_agent.models.schemas import NOT_REPORTED

    insight = _valid_insight()
    insight.limitations = [NOT_REPORTED]
    insight.method = NOT_REPORTED
    assert validate_insights(insight) == []


def test_validate_insights_rejects_fabricated_quote():
    insight = _valid_insight()
    assert validate_insights(insight, source_text="text with real span inside") == []
    assert validate_insights(insight, source_text="unrelated text entirely") != []


def test_validate_insights_requires_evidence_for_full_text():
    insight = _valid_insight()
    insight.evidence = []
    assert any("evidence" in e for e in validate_insights(insight))
    insight.source_scope = "abstract_only"
    assert validate_insights(insight) == []


def test_build_failed_insight_labels_scope_and_reason():
    paper = _rich_abstract_paper()
    failed = build_failed_insight(paper, "quota exhausted", "quota_exhausted")
    assert failed.status == PaperAnalysisStatus.ANALYSIS_FAILED
    assert failed.source_scope == "abstract_only"
    assert failed.is_metadata_only is True
    assert failed.analysis_fail_category == "quota_exhausted"
    assert "quota exhausted" in failed.analysis_error
    assert "from abstract" in failed.abstract_only_summary


@pytest.mark.asyncio
async def test_extract_insights_repairs_invalid_output_once():
    """A fabricated quote triggers exactly one pinned repair call; a fixed
    answer is accepted, a still-broken one raises."""
    from research_agent.extraction.paper_extractor import extract_insights

    paper = PaperMetadata(paper_id="1", title="T", published_date="2024-01-15")
    good = {
        "problem": "p",
        "research_question": "q",
        "key_idea": "k",
        "method": "m",
        "architecture": "a",
        "datasets": [],
        "baselines": [],
        "metrics": [],
        "results": ["r"],
        "main_contribution": [],
        "limitations": [],
        "assumptions": [],
        "evaluation_summary": "",
        "research_area": [],
        "related_concepts": [],
        "paper_role": "application",
        "evidence": [
            {
                "claim": "c",
                "field": "results",
                "section": "Results",
                "page": 2,
                "chunk_id": "1:p2:0",
                "quote": "actually present",
            }
        ],
    }
    bad = dict(good, evidence=[dict(good["evidence"][0], quote="invented numbers 99.9%")])
    prov = {"provider": "groq", "model": "m1", "attempts": 1}
    calls: list[dict] = []

    async def fake_complete_json(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return bad, prov
        return good, prov

    mock_router = AsyncMock()
    mock_router.complete_json = fake_complete_json
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router):
        insight = await extract_insights(paper, "source with actually present span")

    assert len(calls) == 2  # initial + one pinned repair
    assert calls[1].get("pinned") == ("groq", "m1")
    assert insight.evidence[0].quote == "actually present"


@pytest.mark.asyncio
async def test_extract_insights_raises_when_repair_fails():
    from research_agent.extraction.paper_extractor import extract_insights

    paper = PaperMetadata(paper_id="1", title="T", published_date="2024-01-15")
    bad_result = {
        "problem": "",
        "research_question": "",
        "key_idea": "",
        "method": "",
        "architecture": "",
        "datasets": [],
        "baselines": [],
        "metrics": [],
        "results": [],
        "main_contribution": [],
        "limitations": [],
        "assumptions": [],
        "evaluation_summary": "",
        "research_area": [],
        "related_concepts": [],
        "paper_role": "application",
        "evidence": [],
    }
    prov = {"provider": "groq", "model": "m1", "attempts": 1}
    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(return_value=(bad_result, prov))
    with (
        patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router),
        pytest.raises(ExtractionInvalidError),
    ):
        await extract_insights(paper, "some source text")


@pytest.mark.asyncio
async def test_extract_insights_deep_pass_overwrites_weak_fields():
    from research_agent.extraction.paper_extractor import extract_insights

    paper = PaperMetadata(paper_id="1", title="T", published_date="2024-01-15")
    base = {
        "problem": "p",
        "research_question": "q",
        "key_idea": "k",
        "method": "Not explicitly reported in the paper.",
        "architecture": "a",
        "datasets": [],
        "baselines": [],
        "metrics": [],
        "results": [],
        "main_contribution": [],
        "limitations": [],
        "assumptions": [],
        "evaluation_summary": "",
        "research_area": [],
        "related_concepts": [],
        "paper_role": "application",
        "evidence": [
            {
                "claim": "c",
                "field": "method",
                "section": "Method",
                "page": 3,
                "chunk_id": "1:p3:0",
                "quote": "base span",
            }
        ],
    }
    deep = {
        "method": "Deep method from section",
        "architecture": "a",
        "results": ["deep result"],
        "limitations": [],
        "evidence": [
            {
                "claim": "dc",
                "field": "method",
                "section": "Method",
                "page": 3,
                "chunk_id": "1:p3:1",
                "quote": "deep span",
            }
        ],
    }
    prov = {"provider": "groq", "model": "m1", "attempts": 1}
    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(side_effect=[(base, prov), (deep, prov)])
    section_texts = {"Method": "section with base span and deep span inside"}
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router):
        insight = await extract_insights(
            paper,
            "source with base span inside",
            section_texts=section_texts,
            deep_pass_sections=["Method"],
        )
    assert insight.method == "Deep method from section"
    assert "deep result" in insight.results
    assert {e.chunk_id for e in insight.evidence} == {"1:p3:0", "1:p3:1"}


def test_drop_unverified_evidence_keeps_verified_items():
    from research_agent.extraction.paper_extractor import _drop_unverified_evidence

    insight = _valid_insight()
    insight.evidence.append(
        Evidence(claim="invented", section="S", page=1, quote="numbers 99.9% nowhere")
    )
    insight.field_evidence = {"results": list(insight.evidence)}
    pruned = _drop_unverified_evidence(insight, "text with real span inside")
    assert [e.claim for e in pruned.evidence] == ["c"]
    assert [e.claim for e in pruned.field_evidence["results"]] == ["c"]


def test_quote_matching_tolerates_dash_variants_and_trailing_period():
    from research_agent.extraction.paper_extractor import _quote_matches

    source = "state of the art English-to-German translation task, the big model wins"
    assert _quote_matches("English\u2011to\u2013German translation task.", source) is True
    assert _quote_matches("paraphrased claim here", source) is False
    assert _quote_matches("", source) is False


@pytest.mark.asyncio
async def test_extract_insights_prunes_bad_quotes_without_repair_call():
    """Mixed output (some verbatim, some paraphrased quotes) is accepted with
    the bad items dropped — no repair call is spent on quote-only problems."""
    from research_agent.extraction.paper_extractor import extract_insights

    paper = PaperMetadata(paper_id="1", title="T", published_date="2024-01-15")
    result = {
        "problem": "p",
        "research_question": "q",
        "key_idea": "k",
        "method": "m",
        "architecture": "a",
        "datasets": [],
        "baselines": [],
        "metrics": [],
        "results": ["r"],
        "main_contribution": [],
        "limitations": [],
        "assumptions": [],
        "evaluation_summary": "",
        "research_area": [],
        "related_concepts": [],
        "paper_role": "application",
        "evidence": [
            {
                "claim": "good",
                "field": "results",
                "section": "Results",
                "page": 2,
                "chunk_id": "1:p2:0",
                "quote": "actually present",
            },
            {
                "claim": "paraphrased",
                "field": "method",
                "section": "Method",
                "page": 3,
                "chunk_id": "1:p3:0",
                "quote": "loosely reworded idea",
            },
        ],
    }
    prov = {"provider": "groq", "model": "m1", "attempts": 1}
    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(return_value=(result, prov))
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router):
        insight = await extract_insights(paper, "source with actually present span")
    assert mock_router.complete_json.await_count == 1  # no repair spent
    assert [e.claim for e in insight.evidence] == ["good"]
