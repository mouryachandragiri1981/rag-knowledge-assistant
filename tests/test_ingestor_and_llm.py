from unittest.mock import MagicMock, patch

import fitz
from llama_index.core.embeddings import MockEmbedding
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


def test_get_embed_model_uses_config_and_caches(monkeypatch):
    ingestor.clear_embed_cache()
    monkeypatch.setenv("EMBED_MODEL", "custom/embed-model")
    monkeypatch.setenv("EMBED_BATCH_SIZE", "48")
    with patch("ingestor.HuggingFaceEmbedding") as embed_cls:
        m1 = ingestor.get_embed_model()
        m2 = ingestor.get_embed_model()
    embed_cls.assert_called_once_with(
        model_name="custom/embed-model", embed_batch_size=48
    )
    assert m1 is m2
    ingestor.clear_embed_cache()


def test_load_pdf_documents_with_pymupdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page one content")
    doc.new_page()  # blank page should be skipped
    p3 = doc.new_page()
    p3.insert_text((72, 72), "Page three content")
    doc.save(str(pdf_path))
    doc.close()

    docs = ingestor._load_pdf_documents([pdf_path])
    assert len(docs) == 2
    assert docs[0].metadata["file_name"] == "sample.pdf"
    assert docs[0].metadata["page_label"] == "1"
    assert "Page one content" in docs[0].text
    assert docs[1].metadata["page_label"] == "3"
    assert "Page three content" in docs[1].text


def test_get_indexed_files_and_clear_index():
    mock_collection = MagicMock()
    mock_collection.count.return_value = 3
    mock_collection.get.return_value = {
        "metadatas": [
            {"file_name": "b.pdf"},
            {"file_name": "a.pdf"},
            {"file_name": "a.pdf"},
        ]
    }
    mock_client = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_collection

    with patch("ingestor.chromadb.EphemeralClient", return_value=mock_client):
        counts = ingestor.get_indexed_files(chroma_mode="memory")
        assert counts == {"a.pdf": 2, "b.pdf": 1}

        ingestor.clear_index(chroma_mode="memory")
        mock_client.delete_collection.assert_called_once_with("rag_docs")


def test_ingest_skips_already_indexed_files(tmp_path):
    pdf_a = tmp_path / "a.pdf"
    pdf_b = tmp_path / "b.pdf"
    for p, txt in [(pdf_a, "Alpha"), (pdf_b, "Beta")]:
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), txt)
        doc.save(str(p))
        doc.close()

    mock_collection = MagicMock()
    mock_collection.count.return_value = 2
    mock_collection.get.return_value = {"metadatas": [{"file_name": "a.pdf"}]}
    mock_client = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_collection

    with (
        patch("ingestor.chromadb.EphemeralClient", return_value=mock_client),
        patch("ingestor.get_embed_model", return_value=MockEmbedding(embed_dim=8)),
        patch("ingestor.VectorStoreIndex.from_documents") as from_docs,
    ):
        _, msg = ingestor.ingest_documents(
            chroma_mode="memory",
            file_paths=[pdf_a, pdf_b],
            skip_existing=True,
        )

    assert "Indexed 1 file(s)" in msg
    assert "Skipped 1 already-indexed file(s)" in msg
    indexed_docs = from_docs.call_args.args[0]
    assert len(indexed_docs) == 1
    assert indexed_docs[0].metadata["file_name"] == "b.pdf"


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
