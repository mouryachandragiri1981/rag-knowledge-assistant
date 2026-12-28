from __future__ import annotations

from collections import defaultdict

import numpy as np
import plotly.graph_objects as go

from ingestor import get_chroma_collection
from rag.config import Settings as RagSettings

_DOCUMENT_PALETTE = [
    "#10a37f",
    "#60a5fa",
    "#f59e0b",
    "#c084fc",
    "#f472b6",
    "#34d399",
    "#fb7185",
    "#38bdf8",
    "#a78bfa",
    "#facc15",
]


def get_embeddings_from_chroma(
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
    result = collection.get(include=["embeddings", "documents", "metadatas"])

    raw_embeddings = result.get("embeddings")
    embeddings = np.array(raw_embeddings) if raw_embeddings is not None else np.empty((0,))
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    return embeddings, documents, metadatas


def reduce_to_3d(embeddings):
    """Try UMAP first; fall back to PCA if UMAP/numba is blocked or fails to load."""
    n = len(embeddings)
    try:
        from umap import UMAP

        reducer = UMAP(
            n_components=3,
            n_neighbors=min(15, n - 1),
            min_dist=0.1,
            random_state=42,
        )
        return reducer.fit_transform(embeddings), "UMAP"
    except Exception:
        from sklearn.decomposition import PCA

        return PCA(n_components=3).fit_transform(embeddings), "PCA"


def build_3d_knowledge_map(
    chroma_path: str | None = None,
    chroma_mode: str | None = None,
    collection_name: str | None = None,
    settings: RagSettings | None = None,
):
    embeddings, documents, metadatas = get_embeddings_from_chroma(
        chroma_path=chroma_path,
        chroma_mode=chroma_mode,
        collection_name=collection_name,
        settings=settings,
    )

    if len(embeddings) < 4:
        return None, "Need at least 4 chunks to build visualization."

    coords, method = reduce_to_3d(embeddings)

    grouped_indices: dict[str, list[int]] = defaultdict(list)
    hover_texts: list[str] = []
    for i, (doc, meta) in enumerate(zip(documents, metadatas)):
        file_name = (meta or {}).get("file_name", "Unknown")
        page = (meta or {}).get("page_label", "?")
        snippet = (doc or "")[:140].replace("<", "&lt;").replace(">", "&gt;")
        hover_texts.append(
            f"<b>File:</b> {file_name}<br><b>Page:</b> {page}<br><b>Text:</b> {snippet}..."
        )
        grouped_indices[file_name].append(i)

    traces = []
    for idx, (file_name, indices) in enumerate(sorted(grouped_indices.items())):
        color = _DOCUMENT_PALETTE[idx % len(_DOCUMENT_PALETTE)]
        traces.append(
            go.Scatter3d(
                name=f"{file_name} ({len(indices)})",
                x=coords[indices, 0],
                y=coords[indices, 1],
                z=coords[indices, 2],
                mode="markers",
                marker=dict(
                    size=6,
                    color=color,
                    opacity=0.88,
                    line=dict(width=0.5, color="rgba(255,255,255,0.25)"),
                ),
                hovertemplate="%{customdata}<extra></extra>",
                customdata=[hover_texts[i] for i in indices],
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(
            text=f"Knowledge Map — 3D Embedding Space ({method})",
            font=dict(size=16, color="#f3f4f6"),
        ),
        scene=dict(
            xaxis_title=f"{method}-1",
            yaxis_title=f"{method}-2",
            zaxis_title=f"{method}-3",
            bgcolor="#0f1117",
            xaxis=dict(gridcolor="#262b36", zerolinecolor="#374151"),
            yaxis=dict(gridcolor="#262b36", zerolinecolor="#374151"),
            zaxis=dict(gridcolor="#262b36", zerolinecolor="#374151"),
        ),
        legend=dict(
            bgcolor="rgba(23,25,31,0.85)",
            bordercolor="#2e3440",
            borderwidth=1,
            font=dict(color="#e5e7eb", size=12),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e5e7eb"),
        margin=dict(l=0, r=0, t=44, b=0),
        height=640,
    )

    return (
        fig,
        f"Mapped {len(embeddings)} chunks across {len(grouped_indices)} document(s) using {method}.",
    )


if __name__ == "__main__":
    fig, msg = build_3d_knowledge_map()
    print(msg)
    if fig:
        fig.write_html("knowledge_map.html")
        print("Saved! Open knowledge_map.html in your browser.")
