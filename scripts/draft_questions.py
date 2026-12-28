"""Draft candidate answerable Q&A pairs per PDF page into eval/golden_draft.jsonl.

Only drafts factoid, multi_chunk, and paraphrase candidates (never unanswerable).
Never writes to eval/golden.jsonl; review each draft by hand before promoting it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv
import pypdf

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.llm_client import CachedGroqClient
from rag.config import Settings, get_settings

ALLOWED_DRAFT_TYPES = ("factoid", "multi_chunk", "paraphrase")

DRAFT_SYSTEM_PROMPT = """You draft candidate RAG evaluation questions grounded strictly in the provided PDF page text.
Return ONLY a JSON object with key "candidates": a list of 1 to 3 objects.
Each object must have:
- "question": string
- "type": one of "factoid", "multi_chunk", or "paraphrase" (NEVER "unanswerable")
- "expected_answer": concise factual answer directly supported by the text

Rules:
- Only draft questions whose answer is explicitly stated in the provided page text.
- Never generate unanswerable questions."""


def _parse_candidates(raw_text: str) -> list[dict[str, Any]]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    data = json.loads(text)
    items = data.get("candidates", []) if isinstance(data, dict) else []
    valid: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        q_type = str(item.get("type", "factoid")).strip().lower()
        if q_type not in ALLOWED_DRAFT_TYPES:
            continue
        question = str(item.get("question", "")).strip()
        answer = str(item.get("expected_answer", "")).strip()
        if question and answer:
            valid.append(
                {
                    "question": question,
                    "type": q_type,
                    "expected_answer": answer,
                }
            )
    return valid


def draft_questions(
    corpus_dir: str | Path,
    out_path: str | Path,
    *,
    client: Any | None = None,
    settings: Settings | None = None,
    max_pages_per_pdf: int | None = None,
) -> list[dict[str, Any]]:
    cfg = settings or get_settings()
    corpus = Path(corpus_dir)
    pdfs = sorted(corpus.rglob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {corpus}")

    groq_client = client if client is not None else CachedGroqClient(settings=cfg)
    drafts: list[dict[str, Any]] = []
    counter = 1

    for pdf_path in pdfs:
        reader = pypdf.PdfReader(str(pdf_path))
        labels = reader.page_labels
        total_pages = len(reader.pages)
        limit = total_pages if max_pages_per_pdf is None else min(total_pages, max_pages_per_pdf)

        for idx in range(limit):
            page_label = str(labels[idx]) if idx < len(labels) else str(idx + 1)
            page_text = (reader.pages[idx].extract_text() or "").strip()
            if len(page_text) < 80:
                continue

            response = groq_client.chat.completions.create(
                model=cfg.llm_model,
                messages=[
                    {"role": "system", "content": DRAFT_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"File: {pdf_path.name} | Page label: {page_label}\n\n"
                            f"Page text:\n{page_text[:4000]}"
                        ),
                    },
                ],
                temperature=0.2,
                max_tokens=cfg.llm_max_tokens,
            )
            raw = response.choices[0].message.content
            try:
                candidates = _parse_candidates(raw)
            except Exception:
                continue

            for cand in candidates:
                split = "test" if (counter % 5 == 0) else "dev"
                drafts.append(
                    {
                        "id": f"draft-{counter:03d}",
                        "question": cand["question"],
                        "type": cand["type"],
                        "split": split,
                        "answerable": True,
                        "expected_answer": cand["expected_answer"],
                        "gold_sources": [{"file": pdf_path.name, "page": page_label}],
                    }
                )
                counter += 1

    dest = Path(out_path)
    if dest.name == "golden.jsonl":
        raise ValueError("Refusing to write drafts to golden.jsonl; output must be golden_draft.jsonl.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        for row in drafts:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return drafts


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Draft candidate answerable questions into eval/golden_draft.jsonl"
    )
    parser.add_argument("--corpus", default=settings.eval_corpus_path)
    parser.add_argument("--out", default="eval/golden_draft.jsonl")
    parser.add_argument("--max-pages-per-pdf", type=int, default=None)
    args = parser.parse_args(argv)

    rows = draft_questions(
        args.corpus,
        args.out,
        settings=settings,
        max_pages_per_pdf=args.max_pages_per_pdf,
    )
    print(f"Wrote {len(rows)} draft row(s) to {args.out}. Verify by hand before copying to eval/golden.jsonl.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
