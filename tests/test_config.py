import pytest

from rag.config import Settings, get_settings

_CONFIG_ENV_VARS = [
    "LLM_MODEL",
    "EMBED_MODEL",
    "CLOUD_EMBED_MODEL",
    "EMBED_BATCH_SIZE",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "TOP_K",
    "CONTEXT_K",
    "CHROMA_PATH",
    "CHROMA_MODE",
    "STREAMLIT_CLOUD",
    "CHROMA_COLLECTION",
    "DATA_PATH",
    "HIGH_CONFIDENCE_CUTOFF",
    "MEDIUM_CONFIDENCE_CUTOFF",
    "LLM_TEMPERATURE",
    "LLM_MAX_TOKENS",
]


@pytest.fixture(autouse=True)
def clean_config_env(monkeypatch):
    for var in _CONFIG_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_defaults():
    cfg = get_settings()
    assert isinstance(cfg, Settings)
    assert cfg.llm_model == "openai/gpt-oss-20b"
    assert cfg.embed_model == "BAAI/bge-large-en-v1.5"
    assert cfg.chunk_size == 512
    assert cfg.chunk_overlap == 50
    assert cfg.top_k == 5
    assert cfg.context_k == 3
    assert cfg.chroma_path == "./chroma_db"
    assert cfg.chroma_mode == "persistent"
    assert cfg.high_confidence_cutoff == 0.85
    assert cfg.medium_confidence_cutoff == 0.50


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "custom/model")
    monkeypatch.setenv("EMBED_MODEL", "custom/embed")
    monkeypatch.setenv("CHUNK_SIZE", "256")
    monkeypatch.setenv("CHUNK_OVERLAP", "32")
    monkeypatch.setenv("TOP_K", "8")
    monkeypatch.setenv("CONTEXT_K", "4")
    monkeypatch.setenv("CHROMA_PATH", "./custom_chroma")
    monkeypatch.setenv("CHROMA_MODE", "memory")
    monkeypatch.setenv("HIGH_CONFIDENCE_CUTOFF", "0.90")
    monkeypatch.setenv("MEDIUM_CONFIDENCE_CUTOFF", "0.60")

    cfg = get_settings()
    assert cfg.llm_model == "custom/model"
    assert cfg.embed_model == "custom/embed"
    assert cfg.chunk_size == 256
    assert cfg.chunk_overlap == 32
    assert cfg.top_k == 8
    assert cfg.context_k == 4
    assert cfg.chroma_path == "./custom_chroma"
    assert cfg.chroma_mode == "memory"
    assert cfg.high_confidence_cutoff == 0.90
    assert cfg.medium_confidence_cutoff == 0.60


def test_streamlit_cloud_defaults_chroma_mode_to_memory(monkeypatch):
    monkeypatch.setenv("STREAMLIT_CLOUD", "true")
    cfg = get_settings()
    assert cfg.chroma_mode == "memory"


def test_explicit_chroma_mode_wins_over_streamlit_cloud(monkeypatch):
    monkeypatch.setenv("STREAMLIT_CLOUD", "1")
    monkeypatch.setenv("CHROMA_MODE", "persistent")
    cfg = get_settings()
    assert cfg.chroma_mode == "persistent"


def test_invalid_chroma_mode_raises(monkeypatch):
    monkeypatch.setenv("CHROMA_MODE", "invalid")
    with pytest.raises(ValueError, match="CHROMA_MODE"):
        get_settings()


def test_streamlit_cloud_uses_fast_embed_model(monkeypatch):
    monkeypatch.setenv("STREAMLIT_CLOUD", "1")
    cfg = get_settings()
    assert cfg.embed_model == "BAAI/bge-small-en-v1.5"
    assert cfg.chroma_mode == "memory"


def test_explicit_embed_model_wins_over_streamlit_cloud(monkeypatch):
    monkeypatch.setenv("STREAMLIT_CLOUD", "1")
    monkeypatch.setenv("EMBED_MODEL", "custom/override-embed")
    cfg = get_settings()
    assert cfg.embed_model == "custom/override-embed"


def test_embed_batch_size_override(monkeypatch):
    monkeypatch.setenv("EMBED_BATCH_SIZE", "64")
    cfg = get_settings()
    assert cfg.embed_batch_size == 64
