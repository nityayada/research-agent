"""Unit tests for embedding ranker (mocked)."""

from unittest.mock import MagicMock, patch

from research_agent.models.schemas import PaperMetadata
from research_agent.ranking.semantic_ranker import EmbeddingRanker


def test_embedder_init():
    embedder = EmbeddingRanker(model_name="all-MiniLM-L6-v2")
    assert embedder.model_name == "all-MiniLM-L6-v2"


def test_embedder_rank():
    papers = [
        PaperMetadata(paper_id="1", title="RAG paper", abstract="retrieval augmented generation"),
        PaperMetadata(paper_id="2", title="Other paper", abstract="something else"),
    ]

    # Topic embedding [1,0,0], first paper [0.9,0.1,0.1], second [0.1,0.1,0.9]
    mock_embeddings = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.1], [0.1, 0.1, 0.9]]

    mock_model = MagicMock()
    mock_model.encode = MagicMock(return_value=mock_embeddings)

    with patch(
        "research_agent.ranking.semantic_ranker.SentenceTransformer", return_value=mock_model
    ):
        embedder = EmbeddingRanker()
        result = embedder.rank(papers, topic="RAG")

    assert len(result) == 2
    assert result[0].paper_id == "1"
    assert papers[0].semantic_score is not None


def test_embedder_rank_empty():
    embedder = EmbeddingRanker()
    result = embedder.rank([], topic="RAG")
    assert result == []


def test_encode_returns_numpy_not_device_tensors():
    """Regression: encode must return numpy arrays (MPS tensors crash np.array)."""
    mock_model = MagicMock()
    mock_model.encode = MagicMock(return_value=[[1.0, 0.0], [0.5, 0.5]])

    with patch(
        "research_agent.ranking.semantic_ranker.SentenceTransformer", return_value=mock_model
    ):
        embedder = EmbeddingRanker()
        result = embedder.encode(["a", "b"])

    assert result == [[1.0, 0.0], [0.5, 0.5]]
    _, kwargs = mock_model.encode.call_args
    assert kwargs.get("convert_to_numpy") is True


def test_constructing_the_embedder_does_not_load_weights():
    """Regression: eager loading made a name-only assertion pull ~90MB from the
    HF Hub. Asserted directly because with weights already cached the network
    kill-switch cannot see the regression."""
    with patch("research_agent.ranking.semantic_ranker.SentenceTransformer") as ctor:
        embedder = EmbeddingRanker(model_name="all-MiniLM-L6-v2")
        assert embedder.model_name == "all-MiniLM-L6-v2"
        ctor.assert_not_called()


def test_first_encode_loads_weights_exactly_once():
    mock_model = MagicMock()
    mock_model.encode = MagicMock(return_value=[[1.0, 0.0], [0.5, 0.5]])
    with patch(
        "research_agent.ranking.semantic_ranker.SentenceTransformer", return_value=mock_model
    ) as ctor:
        embedder = EmbeddingRanker()
        embedder.encode(["a", "b"])
        embedder.encode(["c", "d"])
    assert ctor.call_count == 1
