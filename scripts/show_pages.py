"""Print the page_label metadata of each page in PDFs under eval/corpus/."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pypdf

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rag.config import get_settings


def show_pdf_pages(pdf_path: Path) -> None:
    reader = pypdf.PdfReader(str(pdf_path))
    labels = reader.page_labels
    print(f"=== {pdf_path.name} ({len(reader.pages)} pages) ===")
    for idx, page in enumerate(reader.pages):
        label = str(labels[idx]) if idx < len(labels) else str(idx + 1)
        text = " ".join((page.extract_text() or "").split())
        snippet = text[:120] + ("..." if len(text) > 120 else "")
        print(f"  index={idx + 1} | page_label={label!r} | {snippet}")


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Print page_label metadata for PDFs (matching app.py sources)."
    )
    parser.add_argument("pdfs", nargs="*", help="Optional PDF paths (defaults to eval/corpus/)")
    parser.add_argument("--corpus", default=settings.eval_corpus_path)
    args = parser.parse_args(argv)

    paths = [Path(p) for p in args.pdfs] if args.pdfs else sorted(Path(args.corpus).rglob("*.pdf"))
    if not paths:
        print(f"No PDF files found in {args.corpus}.")
        return 1

    for pdf_path in paths:
        show_pdf_pages(pdf_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
