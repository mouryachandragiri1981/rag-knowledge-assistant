import os

import chromadb
from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from rag.config import Settings as RagSettings, get_settings


def get_embed_model(settings: RagSettings | None = None):
    cfg = settings or get_settings()
    return HuggingFaceEmbedding(model_name=cfg.embed_model)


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


def ingest_documents(
    data_path: str | None = None,
    chroma_path: str | None = None,
    chroma_mode: str | None = None,
    collection_name: str | None = None,
    settings: RagSettings | None = None,
    reset_collection: bool = False,
):
    cfg = settings or get_settings()
    src_path = data_path if data_path is not None else cfg.data_path
    col_name = collection_name if collection_name is not None else cfg.chroma_collection

    if not os.path.exists(src_path) or not os.listdir(src_path):
        return None, f"No documents found in {src_path} folder."

    print("Loading documents...")
    documents = SimpleDirectoryReader(
        src_path,
        required_exts=[".pdf"],
        recursive=True,
    ).load_data()

    print("Chunking documents...")
    splitter = SentenceSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )

    print("Loading embedding model...")
    Settings.embed_model = get_embed_model(settings=cfg)
    Settings.llm = None

    print("Setting up ChromaDB...")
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

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print("Building index...")
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        transformations=[splitter],
        show_progress=True,
    )

    print(f"Done! Indexed {len(documents)} document(s).")
    return index, f"Successfully indexed {len(documents)} document(s)."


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
