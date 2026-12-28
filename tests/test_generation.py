from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from rag.generation import Answer, SYSTEM_PROMPT, generate_answer, stream_answer
from rag.retrieval import Chunk


def _make_chunks(count: int) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"id-{i}",
            text=f"text {i}",
            score=0.9 - i * 0.1,
            file="doc.pdf",
            page=str(i + 1),
        )
        for i in range(count)
    ]


def _mock_groq_response(text="Grounded answer.", prompt_tokens=120, completion_tokens=45):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


def test_generate_answer_prompt_slice_and_telemetry(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("CONTEXT_K", raising=False)

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _mock_groq_response()

    chunks = _make_chunks(5)
    with patch("rag.generation.groq_sdk.Groq", return_value=mock_client):
        answer = generate_answer("What is RAG?", chunks)

    assert isinstance(answer, Answer)
    assert answer.text == "Grounded answer."
    assert answer.prompt_tokens == 120
    assert answer.completion_tokens == 45
    assert answer.latency_ms >= 0.0
    assert answer.model == "openai/gpt-oss-20b"

    mock_client.chat.completions.create.assert_called_once()
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "openai/gpt-oss-20b"
    assert call_kwargs["max_tokens"] == 1024
    assert call_kwargs["temperature"] == 0.1
    assert call_kwargs["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Context:\ntext 0\n\ntext 1\n\ntext 2\n\nQuestion: What is RAG?",
        },
    ]


def test_generate_answer_uses_configured_model(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "custom/test-model")
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _mock_groq_response("ok", 10, 5)

    answer = generate_answer("hi", _make_chunks(1), client=mock_client)

    assert answer.model == "custom/test-model"
    assert mock_client.chat.completions.create.call_args.kwargs["model"] == "custom/test-model"


def test_stream_answer_yields_tokens():
    events = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
        SimpleNamespace(choices=[]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))]),
    ]
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = iter(events)

    tokens = list(stream_answer("hi", _make_chunks(2), client=mock_client))

    assert tokens == ["Hello ", "world"]
    assert mock_client.chat.completions.create.call_args.kwargs["stream"] is True
