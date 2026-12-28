"""Search eval/corpus/ PDFs for a term and print matching file, page_label, and snippet."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pypdf

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rag.config import get_settings


def grep_corpus(
    term: str,
    corpus_dir: str | Path,
    *,
    case_sensitive: bool = False,
    context_chars: int = 80,
) -> list[dict[str, str]]:
    corpus = Path(corpus_dir)
    matches: list[dict[str, str]] = []
    if not corpus.exists():
        return matches

    needle = term if case_sensitive else term.lower()
    for pdf_path in sorted(corpus.rglob("*.pdf")):
        reader = pypdf.PdfReader(str(pdf_path))
        labels = reader.page_labels
        for idx, page in enumerate(reader.pages):
            label = str(labels[idx]) if idx < len(labels) else str(idx + 1)
            raw_text = page.extract_text() or ""
            haystack = raw_text if case_sensitive else raw_text.lower()
            pos = haystack.find(needle)
            if pos == -1:
                continue
            start = max(0, pos - context_chars)
            end = min(len(raw_text), pos + len(term) + context_chars)
            snippet = " ".join(raw_text[start:end].split())
            matches.append(
                {
                    "file": pdf_path.name,
                    "page": label,
                    "snippet": snippet,
                }
            )
    return matches


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Grep eval/corpus/ PDFs by page_label to verify absent/present terms."
    )
    parser.add_argument("term", help="Search term")
    parser.add_argument("--corpus", default=settings.eval_corpus_path)
    parser.add_argument("--case-sensitive", action="store_true")
    args = parser.parse_args(argv)

    hits = grep_corpus(args.term, args.corpus, case_sensitive=args.case_sensitive)
    if not hits:
        print(f"No matches for {args.term!r} in {args.corpus}.")
        return 0

    for hit in hits:
        print(f"{hit['file']} | page_label={hit['page']!r} | ...{hit['snippet']}...")
    print(f"Total matching pages: {len(hits)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
