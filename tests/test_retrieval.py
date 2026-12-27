from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from rag.retrieval import Chunk, label_confidence, retrieve


def _make_node(node_id, text, score, metadata=None):
    inner = SimpleNamespace(node_id=node_id, text=text, metadata=metadata)
    return SimpleNamespace(node=inner, node_id=node_id, score=score)


def test_retrieve_returns_chunks_and_uses_default_k():
    mock_index = MagicMock()
    nodes = [
        _make_node("c1", "chunk one", 0.91, {"file_name": "a.pdf", "page_label": "2"}),
        _make_node("c2", "chunk two", None, {}),
    ]
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = nodes

    with patch("rag.retrieval.VectorIndexRetriever", return_value=mock_retriever) as cls_mock:
        chunks = retrieve(mock_index, "What is RAG?")

    cls_mock.assert_called_once_with(index=mock_index, similarity_top_k=5)
    mock_retriever.retrieve.assert_called_once_with("What is RAG?")
    assert chunks == [
        Chunk(chunk_id="c1", text="chunk one", score=0.91, file="a.pdf", page="2"),
        Chunk(chunk_id="c2", text="chunk two", score=0.0, file="Unknown", page="?"),
    ]


def test_retrieve_respects_explicit_k():
    mock_index = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = []

    with patch("rag.retrieval.VectorIndexRetriever", return_value=mock_retriever) as cls_mock:
        chunks = retrieve(mock_index, "q", k=3)

    cls_mock.assert_called_once_with(index=mock_index, similarity_top_k=3)
    assert chunks == []


def test_label_confidence_cutoffs():
    assert label_confidence(0.85) == ("high", "green")
    assert label_confidence(0.849) == ("medium", "orange")
    assert label_confidence(0.50) == ("medium", "orange")
    assert label_confidence(0.499) == ("low", "red")
