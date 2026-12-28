from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import chromadb
import fitz
from llama_index.core import Document, Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from rag.config import Settings as RagSettings, get_settings

_EMBED_MODEL_CACHE: dict[tuple[str, int], HuggingFaceEmbedding] = {}


def clear_embed_cache() -> None:
    """Clear the in-process embedding model cache."""
    _EMBED_MODEL_CACHE.clear()


def get_embed_model(settings: RagSettings | None = None) -> HuggingFaceEmbedding:
    cfg = settings or get_settings()
    key = (cfg.embed_model, cfg.embed_batch_size)
    cached = _EMBED_MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    model = HuggingFaceEmbedding(
        model_name=cfg.embed_model,
        embed_batch_size=cfg.embed_batch_size,
    )
    _EMBED_MODEL_CACHE[key] = model
    return model


def get_chroma_collection(
    chroma_path: str | None = None,
    chroma_mode: str | None = None,
    collection_name: str | None = None,
    settings: RagSettings | None = None,
):
    cfg = settings or get_settings()
    mode = chroma_mode if chroma_mode is not None else cfg.chroma_mode
    path = chroma_path if chroma_path is not None else cfg.chroma_path
    col_name = collection_name if collection_name is not None else cfg.chroma_collection

    if mode == "memory":
        client = chromadb.EphemeralClient()
    else:
        client = chromadb.PersistentClient(path=path)
    collection = client.get_or_create_collection(col_name)
    return client, collection


def clear_index(
    chroma_path: str | None = None,
    chroma_mode: str | None = None,
    collection_name: str | None = None,
    settings: RagSettings | None = None,
) -> None:
    """Delete and recreate the Chroma collection across memory or persistent mode."""
    cfg = settings or get_settings()
    col_name = collection_name if collection_name is not None else cfg.chroma_collection
    client, _ = get_chroma_collection(
        chroma_path=chroma_path,
        chroma_mode=chroma_mode,
        collection_name=col_name,
        settings=cfg,
    )
    try:
        client.delete_collection(col_name)
    except Exception:
        pass
    client.get_or_create_collection(col_name)


def get_indexed_files(
    chroma_path: str | None = None,
    chroma_mode: str | None = None,
    collection_name: str | None = None,
    settings: RagSettings | None = None,
) -> dict[str, int]:
    """Return a sorted mapping of indexed file_name -> chunk count."""
    _, collection = get_chroma_collection(
        chroma_path=chroma_path,
        chroma_mode=chroma_mode,
        collection_name=collection_name,
        settings=settings,
    )
    if collection.count() == 0:
        return {}
    result = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in result.get("metadatas") or []:
        name = (meta or {}).get("file_name", "Unknown")
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items()))


def _load_pdf_documents(pdf_paths: Sequence[Path]) -> list[Document]:
    """Extract per-page Documents using PyMuPDF, falling back to SimpleDirectoryReader."""
    documents: list[Document] = []
    for path in pdf_paths:
        try:
            with fitz.open(str(path)) as doc:
                for idx, page in enumerate(doc):
                    text = page.get_text("text") or ""
                    if not text.strip():
                        continue
                    label = page.get_label() or str(idx + 1)
                    documents.append(
                        Document(
                            text=text,
                            metadata={
                                "file_name": path.name,
                                "file_path": str(path),
                                "page_label": str(label),
                            },
                        )
                    )
        except Exception:
            fallback = SimpleDirectoryReader(input_files=[str(path)]).load_data()
            documents.extend(fallback)
    return documents


def _resolve_pdf_paths(
    src_path: str,
    file_paths: Sequence[str | os.PathLike[str]] | None,
) -> list[Path]:
    if file_paths is not None:
        return [
            Path(p)
            for p in file_paths
            if Path(p).is_file() and Path(p).suffix.lower() == ".pdf"
        ]
    root = Path(src_path)
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.pdf") if p.is_file())


def ingest_documents(
    data_path: str | None = None,
    chroma_path: str | None = None,
    chroma_mode: str | None = None,
    collection_name: str | None = None,
    settings: RagSettings | None = None,
    reset_collection: bool = False,
    file_paths: Sequence[str | os.PathLike[str]] | None = None,
    skip_existing: bool = False,
):
    cfg = settings or get_settings()
    src_path = data_path if data_path is not None else cfg.data_path
    col_name = collection_name if collection_name is not None else cfg.chroma_collection

    pdf_paths = _resolve_pdf_paths(src_path, file_paths)
    if not pdf_paths:
        return None, f"No documents found in {src_path} folder."

    client, collection = get_chroma_collection(
        chroma_path=chroma_path,
        chroma_mode=chroma_mode,
        collection_name=col_name,
        settings=cfg,
    )
    if reset_collection:
        try:
            client.delete_collection(col_name)
        except Exception:
            pass
        collection = client.get_or_create_collection(col_name)

    pending_paths = pdf_paths
    skipped_count = 0
    if skip_existing and not reset_collection and collection.count() > 0:
        existing_meta = collection.get(include=["metadatas"])
        indexed_names = {
            (meta or {}).get("file_name")
            for meta in (existing_meta.get("metadatas") or [])
            if meta and meta.get("file_name")
        }
        pending_paths = [p for p in pdf_paths if p.name not in indexed_names]
        skipped_count = len(pdf_paths) - len(pending_paths)

    if not pending_paths:
        index = load_existing_index(
            chroma_path=chroma_path,
            chroma_mode=chroma_mode,
            collection_name=col_name,
            settings=cfg,
        )
        return (
            index,
            f"All {len(pdf_paths)} file(s) already indexed — skipped re-indexing.",
        )

    documents = _load_pdf_documents(pending_paths)
    if not documents:
        return None, "No readable text found in selected PDF(s)."

    splitter = SentenceSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )

    Settings.embed_model = get_embed_model(settings=cfg)
    Settings.llm = None

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        transformations=[splitter],
        show_progress=False,
    )

    msg = f"Indexed {len(pending_paths)} file(s) ({len(documents)} page(s))."
    if skipped_count:
        msg += f" Skipped {skipped_count} already-indexed file(s)."
    return index, msg


def load_existing_index(
    chroma_path: str | None = None,
    chroma_mode: str | None = None,
    collection_name: str | None = None,
    settings: RagSettings | None = None,
):
    cfg = settings or get_settings()
    _, collection = get_chroma_collection(
        chroma_path=chroma_path,
        chroma_mode=chroma_mode,
        collection_name=collection_name,
        settings=cfg,
    )
    if collection.count() == 0:
        return None

    Settings.embed_model = get_embed_model(settings=cfg)
    Settings.llm = None

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(
        vector_store, storage_context=storage_context
    )
    return index


def get_doc_count(
    chroma_path: str | None = None,
    chroma_mode: str | None = None,
    collection_name: str | None = None,
    settings: RagSettings | None = None,
):
    _, collection = get_chroma_collection(
        chroma_path=chroma_path,
        chroma_mode=chroma_mode,
        collection_name=collection_name,
        settings=settings,
    )
    return collection.count()


if __name__ == "__main__":
    index, msg = ingest_documents()
    print(msg)
