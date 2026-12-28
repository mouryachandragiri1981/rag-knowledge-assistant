# Evaluation Harness

## Corpus & Copyrighted PDFs

- Place evaluation PDFs in `eval/corpus/`.
- `.gitignore` keeps `data/` and root/other `*.pdf` files ignored, while negating `eval/corpus/**` so non-copyrighted evaluation documents can be tracked if you choose to commit them.
- **Do not commit copyrighted PDFs.** Keep copyrighted files local in `eval/corpus/` or register public URLs in `scripts/fetch_corpus.py` and download them locally with:

```powershell
.\venv\Scripts\python.exe scripts\fetch_corpus.py
```

## Page Numbering (`page_label`)

Gold sources and retrieved chunks compare pages **as strings** against PDF `page_label` metadata (from `pypdf.PdfReader.page_labels`), which is the exact page label shown in the Streamlit app's sources panel.

Before writing `gold_sources` in `eval/golden.jsonl`, inspect the exact `page_label` strings for your PDFs:

```powershell
.\venv\Scripts\python.exe scripts\show_pages.py
```

To confirm an unanswerable question's topic is absent from the corpus:

```powershell
.\venv\Scripts\python.exe scripts\grep_corpus.py "search term"
```

## Golden Set Workflow

1. Draft answerable candidates (`factoid`, `multi_chunk`, `paraphrase` only) into `eval/golden_draft.jsonl`:
   ```powershell
   .\venv\Scripts\python.exe scripts\draft_questions.py
   ```
2. Verify every row against the PDF, assign `dev`/`test` splits (target ~50 total rows, >= 8 in `test`), and move approved rows into `eval/golden.jsonl`.
3. Hand-write unanswerable rows using `eval/golden_unanswerable_template.jsonl` as a template and confirm absence with `scripts/grep_corpus.py`.
4. Validate `eval/golden.jsonl`:
   ```powershell
   .\venv\Scripts\python.exe eval\validate_golden.py
   ```

## Running, Comparing, and Auditing

- Run baseline (builds isolated persistent index at `eval/.chroma`, never touches `data/` or `chroma_db/`):
  ```powershell
  .\venv\Scripts\python.exe eval\run_eval.py --label baseline
  ```
- Override `rag/config.py` tunables with `--set key=value` (for example `--set top_k=8 --set chunk_size=256`).
- Compare two runs:
  ```powershell
  .\venv\Scripts\python.exe eval\compare.py eval\results\baseline.json eval\results\candidate.json
  ```
- Sample and score a human judge audit:
  ```powershell
  .\venv\Scripts\python.exe eval\audit_judge.py sample --results eval\results\baseline.json
  # Fill in "My verdict:" in eval/results/judge_audit.md, then run:
  .\venv\Scripts\python.exe eval\audit_judge.py score
  ```
