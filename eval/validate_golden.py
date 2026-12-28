"""Validator for eval/golden.jsonl."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any

import pypdf

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rag.config import get_settings

REQUIRED_FIELDS = (
    "id",
    "question",
    "type",
    "split",
    "answerable",
    "expected_answer",
    "gold_sources",
)
VALID_SPLITS = ("dev", "test")
VALID_TYPES = ("factoid", "multi_chunk", "paraphrase", "unanswerable")

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "how", "why", "into", "about", "than", "then", "also", "such", "only", "can",
    "will", "its", "their", "they", "them", "been", "being", "more", "most",
}


@dataclass
class ValidationReport:
    errors: list[str]
    warnings: list[str]
    rows: list[dict[str, Any]]
    split_counts: dict[str, int]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _extract_main_words(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9]{3,}", text.lower())
    return [w for w in words if w not in _STOPWORDS]


def _load_pdf_index(corpus_dir: Path) -> dict[str, dict[str, str]]:
    """Map PDF filename -> {str(page_label): page_text} for every PDF in corpus_dir."""
    pdf_pages: dict[str, dict[str, str]] = {}
    if not corpus_dir.exists():
        return pdf_pages

    for pdf_path in sorted(corpus_dir.rglob("*.pdf")):
        reader = pypdf.PdfReader(str(pdf_path))
        pages_map: dict[str, str] = {}
        labels = reader.page_labels
        for idx, page in enumerate(reader.pages):
            label = str(labels[idx]) if idx < len(labels) else str(idx + 1)
            page_text = page.extract_text() or ""
            # Concatenate if duplicate page labels exist in the same PDF
            if label in pages_map:
                pages_map[label] += "\n" + page_text
            else:
                pages_map[label] = page_text
        pdf_pages[pdf_path.name] = pages_map
        rel_key = pdf_path.relative_to(corpus_dir).as_posix()
        pdf_pages[rel_key] = pages_map
    return pdf_pages


def validate_golden(
    golden_path: str | Path,
    corpus_dir: str | Path,
) -> ValidationReport:
    """Validate golden.jsonl structure, splits, PDF file/page_label existence, and answer words."""
    golden = Path(golden_path)
    corpus = Path(corpus_dir)

    errors: list[str] = []
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []
    split_counts = {"dev": 0, "test": 0}

    if not golden.exists():
        errors.append(
            f"Golden file not found at {golden}. Add PDFs to {corpus}, draft candidates with "
            "scripts/draft_questions.py, verify rows by hand, and save to eval/golden.jsonl."
        )
        return ValidationReport(errors=errors, warnings=warnings, rows=rows, split_counts=split_counts)

    if not corpus.exists():
        errors.append(f"Corpus directory not found: {corpus}")

    pdf_pages = _load_pdf_index(corpus)
    seen_ids: set[str] = set()

    raw_lines = golden.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_no}: invalid JSON ({exc}).")
            continue

        if not isinstance(row, dict):
            errors.append(f"Line {line_no}: row must be a JSON object.")
            continue

        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            errors.append(f"Line {line_no}: missing required fields {missing}.")
            continue

        row_id = row["id"]
        if not isinstance(row_id, str) or not row_id.strip():
            errors.append(f"Line {line_no}: 'id' must be a non-empty string.")
        elif row_id in seen_ids:
            errors.append(f"Line {line_no}: duplicate id {row_id!r}.")
        else:
            seen_ids.add(row_id)

        question = row["question"]
        if not isinstance(question, str) or not question.strip():
            errors.append(f"Line {line_no} ({row_id}): 'question' must be a non-empty string.")

        q_type = row["type"]
        if q_type not in VALID_TYPES:
            errors.append(
                f"Line {line_no} ({row_id}): invalid type {q_type!r}; expected one of {VALID_TYPES}."
            )

        split = row["split"]
        if split not in VALID_SPLITS:
            errors.append(
                f"Line {line_no} ({row_id}): invalid split {split!r}; expected one of {VALID_SPLITS}."
            )
        else:
            split_counts[split] += 1

        answerable = row["answerable"]
        if not isinstance(answerable, bool):
            errors.append(f"Line {line_no} ({row_id}): 'answerable' must be a boolean.")
        elif q_type in VALID_TYPES:
            expected_answerable = q_type != "unanswerable"
            if answerable != expected_answerable:
                errors.append(
                    f"Line {line_no} ({row_id}): type={q_type!r} requires answerable={expected_answerable}."
                )

        expected_answer = row["expected_answer"]
        if not isinstance(expected_answer, str):
            errors.append(f"Line {line_no} ({row_id}): 'expected_answer' must be a string.")
        elif answerable is True and not expected_answer.strip():
            errors.append(f"Line {line_no} ({row_id}): answerable row requires non-empty 'expected_answer'.")

        gold_sources = row["gold_sources"]
        if not isinstance(gold_sources, list):
            errors.append(f"Line {line_no} ({row_id}): 'gold_sources' must be a list.")
        elif answerable is True and len(gold_sources) == 0:
            errors.append(f"Line {line_no} ({row_id}): answerable row requires at least one gold_source.")
        elif answerable is False and len(gold_sources) > 0:
            errors.append(f"Line {line_no} ({row_id}): unanswerable row must have empty gold_sources.")
        else:
            cited_texts: list[str] = []
            for src_idx, src in enumerate(gold_sources):
                if not isinstance(src, dict) or "file" not in src or "page" not in src:
                    errors.append(
                        f"Line {line_no} ({row_id}): gold_sources[{src_idx}] must have 'file' and 'page'."
                    )
                    continue
                src_file = src["file"]
                src_page = src["page"]
                if not isinstance(src_file, str) or not src_file.strip():
                    errors.append(
                        f"Line {line_no} ({row_id}): gold_sources[{src_idx}].file must be a non-empty string."
                    )
                    continue
                if not isinstance(src_page, str) or not src_page.strip():
                    errors.append(
                        f"Line {line_no} ({row_id}): gold_sources[{src_idx}].page must be a non-empty string."
                    )
                    continue

                if src_file not in pdf_pages:
                    errors.append(
                        f"Line {line_no} ({row_id}): gold_sources[{src_idx}].file {src_file!r} not found in {corpus}."
                    )
                    continue

                pages_map = pdf_pages[src_file]
                if src_page not in pages_map:
                    errors.append(
                        f"Line {line_no} ({row_id}): page {src_page!r} not found in {src_file!r} "
                        f"(available page_labels: {list(pages_map.keys())[:10]}...)."
                    )
                    continue
                cited_texts.append(pages_map[src_page])

            if answerable is True and cited_texts and isinstance(expected_answer, str):
                main_words = _extract_main_words(expected_answer)
                if main_words:
                    combined = " ".join(cited_texts).lower()
                    matched = [w for w in main_words if w in combined]
                    if len(matched) / len(main_words) < 0.3:
                        warnings.append(
                            f"Line {line_no} ({row_id}): few main words from expected_answer "
                            f"({len(matched)}/{len(main_words)}) found on cited page(s)."
                        )

        rows.append(row)

    if len(rows) == 0:
        errors.append(f"Golden file {golden} contains 0 rows.")
    else:
        if len(rows) < 30:
            warnings.append(
                f"Golden set has {len(rows)} rows (target is >= 30 rows)."
            )
        if split_counts["test"] < 8:
            warnings.append(
                f"Test split has {split_counts['test']} rows (target is >= 8 rows)."
            )

    return ValidationReport(
        errors=errors,
        warnings=warnings,
        rows=rows,
        split_counts=split_counts,
    )


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Validate eval/golden.jsonl")
    parser.add_argument("--golden", default=settings.eval_golden_path)
    parser.add_argument("--corpus", default=settings.eval_corpus_path)
    args = parser.parse_args(argv)

    report = validate_golden(args.golden, args.corpus)
    for w in report.warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    for e in report.errors:
        print(f"ERROR: {e}", file=sys.stderr)

    print(
        f"Validated {len(report.rows)} rows "
        f"(dev={report.split_counts['dev']}, test={report.split_counts['test']}): "
        f"{len(report.errors)} error(s), {len(report.warnings)} warning(s)."
    )
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
