from unittest.mock import MagicMock, patch

from llama_index.core.llms.mock import MockLLM

import ingestor
import llm


def test_chroma_persistent_mode_even_when_path_missing(monkeypatch, tmp_path):
    missing_dir = tmp_path / "does_not_exist"
    monkeypatch.delenv("STREAMLIT_CLOUD", raising=False)
    monkeypatch.setenv("CHROMA_MODE", "persistent")
    monkeypatch.setenv("CHROMA_PATH", str(missing_dir))

    mock_client = MagicMock()
    with (
        patch("ingestor.chromadb.PersistentClient", return_value=mock_client) as persistent_cls,
        patch("ingestor.chromadb.EphemeralClient") as ephemeral_cls,
    ):
        client, collection = ingestor.get_chroma_collection()

    persistent_cls.assert_called_once_with(path=str(missing_dir))
    ephemeral_cls.assert_not_called()
    mock_client.get_or_create_collection.assert_called_once_with("rag_docs")
    assert client is mock_client
    assert collection is mock_client.get_or_create_collection.return_value


def test_chroma_memory_mode_under_streamlit_cloud(monkeypatch):
    monkeypatch.delenv("CHROMA_MODE", raising=False)
    monkeypatch.setenv("STREAMLIT_CLOUD", "1")

    mock_client = MagicMock()
    with (
        patch("ingestor.chromadb.PersistentClient") as persistent_cls,
        patch("ingestor.chromadb.EphemeralClient", return_value=mock_client) as ephemeral_cls,
    ):
        client, _ = ingestor.get_chroma_collection()

    ephemeral_cls.assert_called_once_with()
    persistent_cls.assert_not_called()
    assert client is mock_client


def test_get_embed_model_uses_config(monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "custom/embed-model")
    with patch("ingestor.HuggingFaceEmbedding") as embed_cls:
        ingestor.get_embed_model()
    embed_cls.assert_called_once_with(model_name="custom/embed-model")


def test_setup_llm_uses_config_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-value-for-offline-test")
    monkeypatch.setenv("LLM_MODEL", "custom/llm-model")

    fake_llm = MockLLM()
    with patch("llm.Groq", return_value=fake_llm) as groq_cls:
        result = llm.setup_llm()

    groq_cls.assert_called_once_with(
        model="custom/llm-model",
        api_key="dummy-value-for-offline-test",
        temperature=0.1,
        max_tokens=1024,
    )
    assert result is fake_llm
