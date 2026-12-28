"""Centralized configuration for the RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from typing import Mapping

VALID_CHROMA_MODES = ("persistent", "memory")

# Fill from the Groq pricing page: {"<model>": {"prompt": <usd_per_1m>, "completion": <usd_per_1m>}}
MODEL_PRICES_PER_1M: dict[str, dict[str, float] | None] = {
    "openai/gpt-oss-20b": None,  # fill from the Groq pricing page
    "openai/gpt-oss-120b": None,  # fill from the Groq pricing page
}


def is_cloud_env() -> bool:
    """Return True when running inside Streamlit Cloud."""
    val = os.getenv("STREAMLIT_CLOUD")
    return bool(val and val.strip())


def _resolve_chroma_mode() -> str:
    explicit = os.getenv("CHROMA_MODE")
    if explicit is not None and explicit.strip() != "":
        mode = explicit.strip().lower()
    elif is_cloud_env():
        mode = "memory"
    else:
        mode = "persistent"

    if mode not in VALID_CHROMA_MODES:
        raise ValueError(
            f"Invalid CHROMA_MODE={mode!r}. Expected one of {VALID_CHROMA_MODES}."
        )
    return mode


def _resolve_embed_model(default_local: str, default_cloud: str) -> str:
    explicit = os.getenv("EMBED_MODEL")
    if explicit is not None and explicit.strip() != "":
        return explicit.strip()
    if is_cloud_env():
        cloud_override = os.getenv("CLOUD_EMBED_MODEL")
        if cloud_override is not None and cloud_override.strip() != "":
            return cloud_override.strip()
        return default_cloud
    return default_local


def _load_model_prices() -> dict[str, dict[str, float] | None]:
    prices: dict[str, dict[str, float] | None] = {
        k: (dict(v) if v is not None else None) for k, v in MODEL_PRICES_PER_1M.items()
    }
    raw = os.getenv("MODEL_PRICES_JSON")
    if raw and raw.strip():
        parsed = json.loads(raw)
        if not isinstance(parsed, Mapping):
            raise ValueError("MODEL_PRICES_JSON must decode to a JSON object.")
        for model_name, entry in parsed.items():
            prices[str(model_name)] = dict(entry) if entry is not None else None
    return prices


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables with baseline defaults."""

    llm_model: str = "openai/gpt-oss-20b"
    judge_model: str = "openai/gpt-oss-120b"
    embed_model: str = "BAAI/bge-large-en-v1.5"
    cloud_embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_batch_size: int = 32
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
    judge_temperature: float = 0.0
    judge_max_tokens: int = 1024
    groq_min_delay_s: float = 2.0
    groq_max_retries: int = 5
    groq_backoff_base_s: float = 2.0
    eval_corpus_path: str = "eval/corpus"
    eval_chroma_path: str = "eval/.chroma"
    eval_golden_path: str = "eval/golden.jsonl"
    eval_results_dir: str = "eval/results"
    eval_cache_dir: str = "eval/.cache"
    model_prices_per_1m: dict[str, dict[str, float] | None] = field(
        default_factory=_load_model_prices
    )

    @classmethod
    def from_env(cls) -> "Settings":
        cloud_embed = os.getenv("CLOUD_EMBED_MODEL", cls.cloud_embed_model)
        return cls(
            llm_model=os.getenv("LLM_MODEL", cls.llm_model),
            judge_model=os.getenv("JUDGE_MODEL", cls.judge_model),
            embed_model=_resolve_embed_model(cls.embed_model, cloud_embed),
            cloud_embed_model=cloud_embed,
            embed_batch_size=int(os.getenv("EMBED_BATCH_SIZE", cls.embed_batch_size)),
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
            judge_temperature=float(
                os.getenv("JUDGE_TEMPERATURE", cls.judge_temperature)
            ),
            judge_max_tokens=int(os.getenv("JUDGE_MAX_TOKENS", cls.judge_max_tokens)),
            groq_min_delay_s=float(os.getenv("GROQ_MIN_DELAY_S", cls.groq_min_delay_s)),
            groq_max_retries=int(os.getenv("GROQ_MAX_RETRIES", cls.groq_max_retries)),
            groq_backoff_base_s=float(
                os.getenv("GROQ_BACKOFF_BASE_S", cls.groq_backoff_base_s)
            ),
            eval_corpus_path=os.getenv("EVAL_CORPUS_PATH", cls.eval_corpus_path),
            eval_chroma_path=os.getenv("EVAL_CHROMA_PATH", cls.eval_chroma_path),
            eval_golden_path=os.getenv("EVAL_GOLDEN_PATH", cls.eval_golden_path),
            eval_results_dir=os.getenv("EVAL_RESULTS_DIR", cls.eval_results_dir),
            eval_cache_dir=os.getenv("EVAL_CACHE_DIR", cls.eval_cache_dir),
            model_prices_per_1m=_load_model_prices(),
        )


def get_settings() -> Settings:
    """Return current settings resolved from environment variables."""
    return Settings.from_env()
