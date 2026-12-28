"""Answer generation using Groq."""

from __future__ import annotations

from dataclasses import dataclass
import os
import time
from typing import Any, Iterator, Sequence

import groq as groq_sdk

from rag.config import Settings, get_settings
from rag.retrieval import Chunk

SYSTEM_PROMPT = """You are a helpful, thorough AI assistant. Answer using ONLY the provided context.
- Give detailed, well-structured answers with clear explanations
- Use bullet points or numbered lists when listing multiple items
- Bold important terms using **term**
- If the question has multiple parts, address each one
- Add relevant context and explanation to make the answer genuinely useful
- If the answer is not in the context, say 'I don't have enough information on that.'
- Never make up information not present in the context"""


@dataclass(frozen=True)
class Answer:
    """Generated answer and call telemetry."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model: str


def _build_messages(
    question: str,
    chunks: Sequence[Chunk],
    cfg: Settings,
) -> list[dict[str, str]]:
    context = "\n\n".join(chunk.text for chunk in chunks[: cfg.context_k])
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


def _resolve_client(client: Any | None) -> Any:
    return (
        client if client is not None else groq_sdk.Groq(api_key=os.getenv("GROQ_API_KEY"))
    )


def generate_answer(
    question: str,
    chunks: Sequence[Chunk],
    *,
    client: Any | None = None,
    settings: Settings | None = None,
) -> Answer:
    """Generate an answer grounded in the top context chunks."""
    cfg = settings or get_settings()
    messages = _build_messages(question, chunks, cfg)
    groq_client = _resolve_client(client)

    start = time.perf_counter()
    response = groq_client.chat.completions.create(
        model=cfg.llm_model,
        messages=messages,
        max_tokens=cfg.llm_max_tokens,
        temperature=cfg.llm_temperature,
    )
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    text = response.choices[0].message.content

    return Answer(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        model=cfg.llm_model,
    )


def stream_answer(
    question: str,
    chunks: Sequence[Chunk],
    *,
    client: Any | None = None,
    settings: Settings | None = None,
) -> Iterator[str]:
    """Stream answer tokens grounded in the top context chunks."""
    cfg = settings or get_settings()
    messages = _build_messages(question, chunks, cfg)
    groq_client = _resolve_client(client)

    stream = groq_client.chat.completions.create(
        model=cfg.llm_model,
        messages=messages,
        max_tokens=cfg.llm_max_tokens,
        temperature=cfg.llm_temperature,
        stream=True,
    )
    for event in stream:
        choices = getattr(event, "choices", None) or []
        if not choices:
            continue
        delta = getattr(choices[0], "delta", None)
        token = getattr(delta, "content", None) if delta is not None else None
        if token:
            yield token
