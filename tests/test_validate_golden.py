import json
from pathlib import Path

import fitz

from eval.validate_golden import validate_golden


def _create_test_pdf(path: Path) -> None:
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Transformers rely on self-attention mechanisms for sequence modeling.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "ChromaDB stores vector embeddings and metadata locally.")
    doc.save(str(path))
    doc.close()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_validate_golden_valid_row_with_size_warnings(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _create_test_pdf(corpus / "sample.pdf")

    golden = tmp_path / "golden.jsonl"
    _write_jsonl(
        golden,
        [
            {
                "id": "q1",
                "question": "What do transformers rely on?",
                "type": "factoid",
                "split": "dev",
                "answerable": True,
                "expected_answer": "Transformers rely on self-attention mechanisms.",
                "gold_sources": [{"file": "sample.pdf", "page": "1"}],
            }
        ],
    )

    report = validate_golden(golden, corpus)
    assert report.ok is True
    assert report.errors == []
    assert any("< 30" in w or "30 rows" in w for w in report.warnings)
    assert any("Test split" in w for w in report.warnings)


def test_validate_golden_catches_broken_rows_and_warns_on_missing_answer_words(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _create_test_pdf(corpus / "sample.pdf")

    golden = tmp_path / "golden.jsonl"
    _write_jsonl(
        golden,
        [
            # Valid row, but expected_answer words don't appear on page 2 -> warning only
            {
                "id": "q1",
                "question": "Unmatched answer text test?",
                "type": "factoid",
                "split": "test",
                "answerable": True,
                "expected_answer": "Quantum entanglement photon teleportation",
                "gold_sources": [{"file": "sample.pdf", "page": "2"}],
            },
            # Duplicate id + invalid split + invalid type
            {
                "id": "q1",
                "question": "Bad metadata",
                "type": "bad_type",
                "split": "val",
                "answerable": True,
                "expected_answer": "Something",
                "gold_sources": [{"file": "sample.pdf", "page": "1"}],
            },
            # Missing PDF file and non-existent page label
            {
                "id": "q2",
                "question": "Missing file",
                "type": "factoid",
                "split": "dev",
                "answerable": True,
                "expected_answer": "Something",
                "gold_sources": [{"file": "missing.pdf", "page": "1"}],
            },
            {
                "id": "q3",
                "question": "Missing page",
                "type": "factoid",
                "split": "dev",
                "answerable": True,
                "expected_answer": "Something",
                "gold_sources": [{"file": "sample.pdf", "page": "99"}],
            },
            # Unanswerable with non-empty gold_sources
            {
                "id": "q4",
                "question": "Unanswerable error",
                "type": "unanswerable",
                "split": "dev",
                "answerable": False,
                "expected_answer": "",
                "gold_sources": [{"file": "sample.pdf", "page": "1"}],
            },
        ],
    )

    report = validate_golden(golden, corpus)
    assert report.ok is False
    joined = "\n".join(report.errors)
    assert "duplicate id" in joined
    assert "invalid type" in joined
    assert "invalid split" in joined
    assert "missing.pdf" in joined
    assert "page '99' not found" in joined
    assert "unanswerable row must have empty gold_sources" in joined
    assert any("few main words" in w for w in report.warnings)
