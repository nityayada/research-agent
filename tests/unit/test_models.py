"""Unit tests for model schemas."""

from research_agent.models.schemas import PaperMetadata, PaperRole, ResearchState


def test_paper_metadata_creation():
    paper = PaperMetadata(
        paper_id="2401.12345",
        title="Test Paper",
        authors=["Author A"],
        abstract="This is a test abstract.",
    )
    assert paper.paper_id == "2401.12345"
    assert paper.title == "Test Paper"
    assert len(paper.authors) == 1


def test_paper_role_enum():
    assert PaperRole.FOUNDATIONAL.value == "foundational"
    assert PaperRole.CORE_METHOD.value == "core_method"


def test_research_state_default():
    state = ResearchState()
    assert state.topic == ""
    assert state.candidate_papers == []
    assert state.selected_papers == []
    assert state.themes == []
    assert state.errors == []


def test_paper_metadata_with_scores():
    paper = PaperMetadata(
        paper_id="2401.12345",
        title="Test",
        bm25_score=0.8,
        semantic_score=0.9,
        combined_score=0.85,
        llm_relevance=0.92,
        llm_role=PaperRole.FOUNDATIONAL,
    )
    assert paper.combined_score == 0.85
    assert paper.llm_role == PaperRole.FOUNDATIONAL
