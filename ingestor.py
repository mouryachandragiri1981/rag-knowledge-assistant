import os

import chromadb
from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from rag.config import get_settings


def get_embed_model():
    settings = get_settings()
    return HuggingFaceEmbedding(model_name=settings.embed_model)


def get_chroma_collection():
    settings = get_settings()
    if settings.chroma_mode == "memory":
        client = chromadb.EphemeralClient()
    else:
        client = chromadb.PersistentClient(path=settings.chroma_path)
    collection = client.get_or_create_collection(settings.chroma_collection)
    return client, collection


def ingest_documents():
    settings = get_settings()
    if not os.path.exists(settings.data_path) or not os.listdir(settings.data_path):
        return None, "No documents found in /data folder."

    print("Loading documents...")
    documents = SimpleDirectoryReader(
        settings.data_path,
        required_exts=[".pdf"],
        recursive=True,
    ).load_data()

    print("Chunking documents...")
    splitter = SentenceSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    print("Loading embedding model...")
    Settings.embed_model = get_embed_model()
    Settings.llm = None

    print("Setting up ChromaDB...")
    _, collection = get_chroma_collection()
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


def load_existing_index():
    _, collection = get_chroma_collection()
    if collection.count() == 0:
        return None

    Settings.embed_model = get_embed_model()
    Settings.llm = None

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(
        vector_store, storage_context=storage_context
    )
    return index


def get_doc_count():
    _, collection = get_chroma_collection()
    return collection.count()


if __name__ == "__main__":
    index, msg = ingest_documents()
    print(msg)
