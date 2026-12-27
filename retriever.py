from rag.generation import generate_answer
from rag.retrieval import label_confidence, retrieve


def query_with_sources(index, question: str, top_k: int | None = None):
    chunks = retrieve(index, question, k=top_k)
    if not chunks:
        return None, []

    sources = []
    for chunk in chunks:
        confidence, color = label_confidence(chunk.score)
        sources.append(
            {
                "text": chunk.text,
                "score": round(chunk.score, 3),
                "confidence": confidence,
                "color": color,
                "file": chunk.file,
                "page": chunk.page,
            }
        )

    answer = generate_answer(question, chunks)
    return answer.text, sources
