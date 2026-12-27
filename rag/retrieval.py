"""Retrieval primitives and confidence labelling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llama_index.core.retrievers import VectorIndexRetriever

from rag.config import Settings, get_settings


@dataclass(frozen=True)
class Chunk:
    """A retrieved document chunk with relevance score and source metadata."""

    chunk_id: str
    text: str
    score: float
    file: str
    page: str


def label_confidence(
    score: float, settings: Settings | None = None
) -> tuple[str, str]:
    """Map a similarity score to (confidence_label, display_color)."""
    cfg = settings or get_settings()
    if score >= cfg.high_confidence_cutoff:
        return "high", "green"
    if score >= cfg.medium_confidence_cutoff:
        return "medium", "orange"
    return "low", "red"


def retrieve(
    index: Any,
    question: str,
    k: int | None = None,
    *,
    settings: Settings | None = None,
) -> list[Chunk]:
    """Retrieve the top-k chunks for a question from a LlamaIndex index."""
    cfg = settings or get_settings()
    top_k = cfg.top_k if k is None else k

    retriever = VectorIndexRetriever(index=index, similarity_top_k=top_k)
    nodes = retriever.retrieve(question)

    chunks: list[Chunk] = []
    for node_with_score in nodes:
        score = float(node_with_score.score) if node_with_score.score else 0.0
        inner = getattr(node_with_score, "node", node_with_score)
        metadata = getattr(inner, "metadata", None) or {}
        chunk_id = (
            getattr(inner, "node_id", None)
            or getattr(node_with_score, "node_id", "")
            or ""
        )
        chunks.append(
            Chunk(
                chunk_id=str(chunk_id),
                text=getattr(inner, "text", ""),
                score=score,
                file=metadata.get("file_name", "Unknown"),
                page=metadata.get("page_label", "?"),
            )
        )
    return chunks
