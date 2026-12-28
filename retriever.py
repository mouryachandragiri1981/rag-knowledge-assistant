from __future__ import annotations

from typing import Any, Iterator, Sequence

from rag.config import Settings
from rag.generation import generate_answer, stream_answer
from rag.retrieval import Chunk, label_confidence, retrieve


def _format_sources(
    chunks: Sequence[Chunk],
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for chunk in chunks:
        confidence, color = label_confidence(chunk.score, settings=settings)
        sources.append(
            {
                "text": chunk.text,
                "score": round(chunk.score, 3),
                "confidence": confidence,
                "color": color,
                "file": chunk.file,
                "page": chunk.page,
            }
        )
    return sources


def query_with_sources(
    index,
    question: str,
    top_k: int | None = None,
    *,
    client: Any | None = None,
    settings: Settings | None = None,
):
    chunks = retrieve(index, question, k=top_k, settings=settings)
    if not chunks:
        return None, []

    sources = _format_sources(chunks, settings=settings)
    answer = generate_answer(question, chunks, client=client, settings=settings)
    return answer.text, sources


def stream_query_with_sources(
    index,
    question: str,
    top_k: int | None = None,
    *,
    client: Any | None = None,
    settings: Settings | None = None,
) -> tuple[Iterator[str] | None, list[dict[str, Any]]]:
    """Retrieve chunks and return a token stream alongside formatted sources."""
    chunks = retrieve(index, question, k=top_k, settings=settings)
    if not chunks:
        return None, []

    sources = _format_sources(chunks, settings=settings)
    stream = stream_answer(question, chunks, client=client, settings=settings)
    return stream, sources
