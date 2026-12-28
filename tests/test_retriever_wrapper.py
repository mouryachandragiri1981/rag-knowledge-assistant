from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import retriever


def _make_node(node_id, text, score, file_name, page_label):
    inner = SimpleNamespace(
        node_id=node_id,
        text=text,
        metadata={"file_name": file_name, "page_label": page_label},
    )
    return SimpleNamespace(node=inner, node_id=node_id, score=score)


def test_query_with_sources_empty_returns_none_and_empty_list():
    mock_index = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = []

    with (
        patch("rag.retrieval.VectorIndexRetriever", return_value=mock_retriever),
        patch("rag.generation.groq_sdk.Groq") as groq_cls,
    ):
        answer, sources = retriever.query_with_sources(mock_index, "missing topic")

    assert answer is None
    assert sources == []
    groq_cls.assert_not_called()


def test_query_with_sources_exact_return_shape():
    mock_index = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        _make_node("n1", "high text", 0.8567, "guide.pdf", "1"),
        _make_node("n2", "med text", 0.5, "guide.pdf", "2"),
        _make_node("n3", "low text", 0.4912, "notes.pdf", "5"),
    ]

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Final answer"))],
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=20),
    )

    with (
        patch("rag.retrieval.VectorIndexRetriever", return_value=mock_retriever),
        patch("rag.generation.groq_sdk.Groq", return_value=mock_client),
    ):
        answer, sources = retriever.query_with_sources(mock_index, "Explain this")

    assert answer == "Final answer"
    assert isinstance(sources, list)
    assert len(sources) == 3
    for src in sources:
        assert set(src.keys()) == {"text", "score", "confidence", "color", "file", "page"}

    assert sources == [
        {
            "text": "high text",
            "score": 0.857,
            "confidence": "high",
            "color": "green",
            "file": "guide.pdf",
            "page": "1",
        },
        {
            "text": "med text",
            "score": 0.5,
            "confidence": "medium",
            "color": "orange",
            "file": "guide.pdf",
            "page": "2",
        },
        {
            "text": "low text",
            "score": 0.491,
            "confidence": "low",
            "color": "red",
            "file": "notes.pdf",
            "page": "5",
        },
    ]


def test_stream_query_with_sources_yields_tokens_and_sources():
    mock_index = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        _make_node("n1", "high text", 0.9, "guide.pdf", "1"),
    ]
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = iter(
        [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Part 1 "))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Part 2"))]),
        ]
    )

    with (
        patch("rag.retrieval.VectorIndexRetriever", return_value=mock_retriever),
        patch("rag.generation.groq_sdk.Groq", return_value=mock_client),
    ):
        stream, sources = retriever.stream_query_with_sources(mock_index, "Explain")
        collected = "".join(stream)

    assert collected == "Part 1 Part 2"
    assert len(sources) == 1
    assert sources[0]["confidence"] == "high"


def test_stream_query_with_sources_empty_returns_none():
    mock_index = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = []

    with patch("rag.retrieval.VectorIndexRetriever", return_value=mock_retriever):
        stream, sources = retriever.stream_query_with_sources(mock_index, "Missing")

    assert stream is None
    assert sources == []
