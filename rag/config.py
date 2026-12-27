"""Centralized configuration for the RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import os

VALID_CHROMA_MODES = ("persistent", "memory")


def _resolve_chroma_mode() -> str:
    explicit = os.getenv("CHROMA_MODE")
    if explicit is not None and explicit.strip() != "":
        mode = explicit.strip().lower()
    elif os.getenv("STREAMLIT_CLOUD"):
        mode = "memory"
    else:
        mode = "persistent"

    if mode not in VALID_CHROMA_MODES:
        raise ValueError(
            f"Invalid CHROMA_MODE={mode!r}. Expected one of {VALID_CHROMA_MODES}."
        )
    return mode


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables with baseline defaults."""

    llm_model: str = "openai/gpt-oss-20b"
    embed_model: str = "BAAI/bge-large-en-v1.5"
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 5
    context_k: int = 3
    chroma_path: str = "./chroma_db"
    chroma_mode: str = "persistent"
    chroma_collection: str = "rag_docs"
    data_path: str = "./data"
    high_confidence_cutoff: float = 0.85
    medium_confidence_cutoff: float = 0.50
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            llm_model=os.getenv("LLM_MODEL", cls.llm_model),
            embed_model=os.getenv("EMBED_MODEL", cls.embed_model),
            chunk_size=int(os.getenv("CHUNK_SIZE", cls.chunk_size)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", cls.chunk_overlap)),
            top_k=int(os.getenv("TOP_K", cls.top_k)),
            context_k=int(os.getenv("CONTEXT_K", cls.context_k)),
            chroma_path=os.getenv("CHROMA_PATH", cls.chroma_path),
            chroma_mode=_resolve_chroma_mode(),
            chroma_collection=os.getenv("CHROMA_COLLECTION", cls.chroma_collection),
            data_path=os.getenv("DATA_PATH", cls.data_path),
            high_confidence_cutoff=float(
                os.getenv("HIGH_CONFIDENCE_CUTOFF", cls.high_confidence_cutoff)
            ),
            medium_confidence_cutoff=float(
                os.getenv("MEDIUM_CONFIDENCE_CUTOFF", cls.medium_confidence_cutoff)
            ),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", cls.llm_temperature)),
            llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", cls.llm_max_tokens)),
        )


def get_settings() -> Settings:
    """Return current settings resolved from environment variables."""
    return Settings.from_env()
