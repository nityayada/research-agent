"""Unit tests for paper extraction."""

from unittest.mock import AsyncMock, patch

import pytest

from research_agent.extraction.paper_extractor import (
    _extract_year,
    _metadata_insight,
    _sentences,
    build_analysis_digest,
    validate_insights,
)
from research_agent.models.schemas import PaperInsight, PaperMetadata, PaperRole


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
        "research_area": ["NLP", "Information Retrieval"],
        "related_concepts": ["retrieval", "generation"],
        "paper_role": "core_method",
        "evidence": [
            {"claim": "RAG improves performance.", "section": "Experiments", "page": 7},
        ],
    }

    mock_client = AsyncMock()
    mock_client.complete_json = AsyncMock(return_value=mock_result)

    with patch("research_agent.extraction.paper_extractor.LLMClient", return_value=mock_client):
        from research_agent.extraction.paper_extractor import extract_insights

        insight = await extract_insights(paper, "Full paper text here.")

    assert insight.paper_id == "1"
    assert insight.title == "Test Paper"
    assert insight.year == 2024
    assert insight.problem == "The problem of retrieval in NLP."
    assert insight.key_idea == "Augmenting LLMs with external knowledge."
    assert insight.paper_role == PaperRole.CORE_METHOD
    assert len(insight.evidence) == 1
    assert insight.evidence[0].claim == "RAG improves performance."
    assert insight.evidence[0].section == "Experiments"


@pytest.mark.asyncio
async def test_extract_insights_fallback():
    paper = PaperMetadata(
        paper_id="1",
        title="Test Paper",
        authors=["Author A"],
        abstract="Test abstract.",
        published_date="2024-01-15",
    )

    mock_client = AsyncMock()
    mock_client.complete_json = AsyncMock(side_effect=Exception("LLM failed"))

    with patch("research_agent.extraction.paper_extractor.LLMClient", return_value=mock_client):
        from research_agent.extraction.paper_extractor import extract_insights

        insight = await extract_insights(paper, "Full paper text here.")

    assert insight.paper_id == "1"
    assert insight.title == "Test Paper"
    assert insight.year == 2024
    assert insight.is_metadata_only is True
    assert insight.problem == "Test abstract."  # opening sentences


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

    async def fake_complete_json(**kwargs):
        seen.append(kwargs["messages"][0]["content"])
        return {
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
            "research_area": [],
            "related_concepts": [],
            "paper_role": "application",
            "evidence": [],
        }

    mock_client = AsyncMock()
    mock_client.complete_json = fake_complete_json
    with patch("research_agent.extraction.paper_extractor.LLMClient", return_value=mock_client):
        from research_agent.extraction.paper_extractor import extract_insights

        await extract_insights(paper, long_text)
    assert len(seen) == 1
    assert len(seen[0]) > 10000
