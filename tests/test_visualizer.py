from unittest.mock import MagicMock, patch

import numpy as np

import visualizer


def test_build_3d_knowledge_map_requires_minimum_chunks():
    with patch(
        "visualizer.get_embeddings_from_chroma",
        return_value=(np.zeros((3, 4)), ["a", "b", "c"], [{}, {}, {}]),
    ):
        fig, msg = visualizer.build_3d_knowledge_map()

    assert fig is None
    assert "at least 4 chunks" in msg


def test_build_3d_knowledge_map_groups_traces_by_document():
    embeddings = np.array(
        [
            [0.0, 0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6, 0.7],
            [0.8, 0.9, 1.0, 1.1],
            [1.2, 1.3, 1.4, 1.5],
        ]
    )
    docs = ["doc a1", "doc b1", "doc a2", "doc b2"]
    metas = [
        {"file_name": "a.pdf", "page_label": "1"},
        {"file_name": "b.pdf", "page_label": "1"},
        {"file_name": "a.pdf", "page_label": "2"},
        {"file_name": "b.pdf", "page_label": "2"},
    ]
    mock_collection = MagicMock()
    mock_collection.get.return_value = {
        "embeddings": embeddings,
        "documents": docs,
        "metadatas": metas,
    }

    with (
        patch("visualizer.get_chroma_collection", return_value=(MagicMock(), mock_collection)),
        patch(
            "visualizer.reduce_to_3d",
            return_value=(np.arange(12, dtype=float).reshape(4, 3), "PCA"),
        ),
    ):
        fig, msg = visualizer.build_3d_knowledge_map(chroma_mode="memory")

    assert fig is not None
    assert "4 chunks across 2 document(s) using PCA" in msg
    trace_names = [t.name for t in fig.data]
    assert trace_names == ["a.pdf (2)", "b.pdf (2)"]
    assert all(t.mode == "markers" for t in fig.data)
