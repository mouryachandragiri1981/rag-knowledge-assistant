# Project rules
- Python 3.11 on Windows + PowerShell. Venv is .\venv. Install with `uv pip install`, then add the package to requirements.txt (test-only packages go in requirements-dev.txt).
- Never read, print, edit or commit .env or any API key. Never put keys in code, logs or tests.
- Keep LlamaIndex + ChromaDB + Groq. Do not add LangChain or other large frameworks without asking.
- Every phase adds pytest tests. Mock the Groq client; tests must pass offline.
- All tunables (models, top_k, chunk size, thresholds) live in rag/config.py and can be overridden by env vars. No hard-coded model names elsewhere.
- Small commits, one change each. Before finishing a task run pytest and show the output.
- Never invent numbers. Any metric in docs or README must come from a file in eval/results/.
- Windows blocks some native DLLs (llvmlite/numba), so UMAP falls back to PCA. Do not add dependencies that need numba.
- Ask before deleting files or changing the visible behaviour of app.py.