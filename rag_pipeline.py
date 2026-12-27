from dotenv import load_dotenv

from ingestor import get_doc_count, load_existing_index
from llm import setup_llm
from retriever import query_with_sources

load_dotenv()


def ask(question: str):
    print(f"\nQuestion: {question}")
    print("-" * 50)

    # Load LLM
    setup_llm()

    # Load index
    index = load_existing_index()
    if not index:
        print("No documents indexed yet! Run ingestor.py first.")
        return

    # Query with sources
    answer, sources = query_with_sources(index, question)

    if not answer:
        print("No relevant information found in the knowledge base.")
        return

    print(f"\nAnswer:\n{answer}")
    print(f"\nSources found: {len(sources)}")
    for i, src in enumerate(sources, 1):
        print(f"\n[Source {i}] File: {src['file']} | Page: {src['page']}")
        print(f"  Confidence: {src['confidence'].upper()} (score: {src['score']})")
        print(f"  Text: {src['text'][:200]}...")


if __name__ == "__main__":
    print(f"Documents in knowledge base: {get_doc_count()}")

    # Test questions
    questions = [
        "What is RAG and how does it work?",
        "What are the best vector databases?",
        "What is the difference between PCA and UMAP?",
    ]

    for q in questions:
        ask(q)
        print("\n" + "=" * 60)
