"""Download corpus PDFs from a URL list into eval/corpus/."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rag.config import get_settings

# Add (filename, url) pairs here for documents that cannot be committed to git.
CORPUS_URLS: list[tuple[str, str]] = [
    # ("example.pdf", "https://example.com/example.pdf"),
]


def fetch_corpus(
    urls: list[tuple[str, str]],
    corpus_dir: str | Path,
    *,
    force: bool = False,
) -> list[Path]:
    target_dir = Path(corpus_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    for filename, url in urls:
        dest = target_dir / filename
        if dest.exists() and not force:
            print(f"Skipping existing file: {dest}")
            continue
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
        downloaded.append(dest)
    return downloaded


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Fetch corpus PDFs into eval/corpus/")
    parser.add_argument("--corpus", default=settings.eval_corpus_path)
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args(argv)

    if not CORPUS_URLS:
        print(
            "CORPUS_URLS is empty in scripts/fetch_corpus.py. "
            "Add (filename, url) entries or place PDFs directly into eval/corpus/."
        )
        return 0

    fetch_corpus(CORPUS_URLS, args.corpus, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
