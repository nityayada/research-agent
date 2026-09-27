"""Unit tests for paper extraction."""

from unittest.mock import AsyncMock, patch

import pytest

from research_agent.extraction.paper_extractor import (
    _extract_year,
    _metadata_insight,
    _sentences,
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
    assert insight.key_idea == "Sentence four. Sentence five concludes the study with a measurable contribution."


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
