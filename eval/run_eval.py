"""End-to-end evaluation runner for the RAG pipeline."""

from __future__ import annotations

import argparse
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv

from eval.llm_client import CachedGroqClient
from eval.metrics import (
    check_cited_pages,
    compute_metrics_by_split,
    compute_retrieval_metrics,
    is_abstention,
    judge_correctness,
    judge_faithfulness,
)
from eval.validate_golden import validate_golden
import ingestor
from rag.config import Settings, get_settings
from rag.generation import generate_answer
from rag.retrieval import retrieve


def parse_override_value(raw: str, current_val: Any) -> Any:
    """Coerce CLI --set value to match the target Settings field type."""
    if isinstance(current_val, bool):
        lowered = raw.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"Invalid boolean value {raw!r}")
    if isinstance(current_val, int):
        return int(raw)
    if isinstance(current_val, float):
        return float(raw)
    if isinstance(current_val, str):
        return raw
    raise ValueError(f"Setting field of type {type(current_val).__name__} cannot be set via --set.")


def apply_overrides(settings: Settings, overrides: list[str] | None) -> Settings:
    """Apply --set key=value overrides to a Settings instance."""
    if not overrides:
        return settings

    valid_fields = {f.name: f for f in fields(Settings)}
    updates: dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --set override {item!r}; expected key=value.")
        raw_key, raw_val = item.split("=", 1)
        key = raw_key.strip().lower()
        if key not in valid_fields:
            raise ValueError(
                f"Unknown setting {raw_key!r}. Valid keys: {sorted(valid_fields)}"
            )
        current_val = getattr(settings, key)
        updates[key] = parse_override_value(raw_val.strip(), current_val)
    return replace(settings, **updates)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _config_fingerprint(cfg: Settings) -> str:
    payload = {
        "llm_model": cfg.llm_model,
        "judge_model": cfg.judge_model,
        "embed_model": cfg.embed_model,
        "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap,
        "top_k": cfg.top_k,
        "context_k": cfg.context_k,
        "llm_temperature": cfg.llm_temperature,
        "llm_max_tokens": cfg.llm_max_tokens,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _load_checkpoint(checkpoint_path: Path, expected_fp: str) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return completed
    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            entry = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if entry.get("config_fingerprint") == expected_fp and "result" in entry:
            row = entry["result"]
            completed[str(row["id"])] = row
    return completed


def _serialize_chunk(chunk: Any) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "score": round(float(chunk.score), 4),
        "file": chunk.file,
        "page": str(chunk.page),
    }


def evaluate_row(
    row: dict[str, Any],
    *,
    index: Any,
    client: Any,
    settings: Settings,
) -> dict[str, Any]:
    """Run retrieval, generation, and judging for a single golden row."""
    chunks = retrieve(index, row["question"], k=settings.top_k, settings=settings)
    answer = generate_answer(
        row["question"], chunks, client=client, settings=settings
    )
    abstained = is_abstention(answer.text)
    retrieval = (
        compute_retrieval_metrics(chunks, row["gold_sources"])
        if row["answerable"]
        else {"hit@1": None, "hit@3": None, "hit@5": None, "mrr": None}
    )
    citation_check = check_cited_pages(answer.text, chunks)

    judge_prompt_tokens = 0
    judge_completion_tokens = 0

    if row["answerable"]:
        if abstained:
            correctness = {
                "verdict": "wrong",
                "reason": "Model abstained on an answerable question.",
                "model": settings.judge_model,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
        else:
            correctness = judge_correctness(
                row["question"],
                row["expected_answer"],
                answer.text,
                client=client,
                settings=settings,
            )
            judge_prompt_tokens += correctness["prompt_tokens"]
            judge_completion_tokens += correctness["completion_tokens"]
    else:
        correctness = None

    sent_chunks = chunks[: settings.context_k]
    faithfulness = judge_faithfulness(
        row["question"],
        answer.text,
        sent_chunks,
        client=client,
        settings=settings,
    )
    judge_prompt_tokens += faithfulness["prompt_tokens"]
    judge_completion_tokens += faithfulness["completion_tokens"]

    return {
        "id": row["id"],
        "question": row["question"],
        "type": row["type"],
        "split": row["split"],
        "answerable": row["answerable"],
        "expected_answer": row["expected_answer"],
        "gold_sources": row["gold_sources"],
        "model_answer": answer.text,
        "abstained": abstained,
        "retrieved_chunks": [_serialize_chunk(c) for c in chunks],
        "context_chunks": [_serialize_chunk(c) for c in sent_chunks],
        "retrieval": retrieval,
        "citation_check": citation_check,
        "correctness": correctness,
        "faithfulness": faithfulness,
        "latency_ms": answer.latency_ms,
        "generation_model": answer.model,
        "generation_prompt_tokens": answer.prompt_tokens,
        "generation_completion_tokens": answer.completion_tokens,
        "judge_model": settings.judge_model,
        "judge_prompt_tokens": judge_prompt_tokens,
        "judge_completion_tokens": judge_completion_tokens,
    }


def run_evaluation(
    label: str,
    *,
    overrides: list[str] | None = None,
    fresh: bool = False,
    settings: Settings | None = None,
    client: Any | None = None,
) -> Path:
    """Validate golden.jsonl, build isolated eval index, run all rows, and write JSON results."""
    base_cfg = settings or get_settings()
    cfg = apply_overrides(base_cfg, overrides)

    if cfg.judge_model == cfg.llm_model:
        raise ValueError(
            f"Judge model ({cfg.judge_model!r}) must differ from answering model ({cfg.llm_model!r})."
        )

    golden_path = Path(cfg.eval_golden_path)
    if not golden_path.exists():
        raise FileNotFoundError(
            f"Missing {golden_path}. Place PDFs in {cfg.eval_corpus_path}, draft questions with "
            "'python scripts/draft_questions.py', verify them by hand into eval/golden.jsonl, "
            "and re-run eval/run_eval.py."
        )

    report = validate_golden(golden_path, cfg.eval_corpus_path)
    for w in report.warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    for e in report.errors:
        print(f"ERROR: {e}", file=sys.stderr)
    if not report.ok:
        raise ValueError(
            f"Golden set validation failed with {len(report.errors)} error(s). Fix errors before running eval."
        )

    # Always build isolated persistent eval index under eval_chroma_path (never touches data/ or chroma_db/).
    index, msg = ingestor.ingest_documents(
        data_path=cfg.eval_corpus_path,
        chroma_path=cfg.eval_chroma_path,
        chroma_mode="persistent",
        collection_name=cfg.chroma_collection,
        settings=cfg,
        reset_collection=True,
    )
    if index is None:
        raise RuntimeError(f"Failed to build eval index: {msg}")

    groq_client = client if client is not None else CachedGroqClient(settings=cfg)

    results_dir = Path(cfg.eval_results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = results_dir / f"{label}.checkpoint.jsonl"
    out_path = results_dir / f"{label}.json"

    fp = _config_fingerprint(cfg)
    if fresh and checkpoint_path.exists():
        checkpoint_path.unlink()

    completed = {} if fresh else _load_checkpoint(checkpoint_path, fp)
    ordered_results: list[dict[str, Any]] = []

    for idx, row in enumerate(report.rows, start=1):
        row_id = str(row["id"])
        if row_id in completed:
            print(f"[{idx}/{len(report.rows)}] Resuming cached result for {row_id}")
            ordered_results.append(completed[row_id])
            continue

        print(f"[{idx}/{len(report.rows)}] Evaluating {row_id} ({row['split']}/{row['type']})")
        detail = evaluate_row(row, index=index, client=groq_client, settings=cfg)
        ordered_results.append(detail)
        with checkpoint_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {"config_fingerprint": fp, "result": detail},
                    ensure_ascii=False,
                )
                + "\n"
            )

    metrics = compute_metrics_by_split(
        ordered_results, model_prices_per_1m=cfg.model_prices_per_1m
    )

    payload = {
        "label": label,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "models": {
            "llm_model": cfg.llm_model,
            "judge_model": cfg.judge_model,
            "embed_model": cfg.embed_model,
        },
        "config": asdict(cfg),
        "warnings": report.warnings,
        "metrics": metrics,
        "results": ordered_results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    all_m = metrics["all"]
    print(f"\nSaved evaluation results to {out_path}")
    for split_name in ("dev", "test", "all"):
        sm = metrics[split_name]
        print(
            f"[{split_name}] n={sm['total_questions']} | "
            f"hit@5={sm['retrieval']['hit@5']['count']}/{sm['retrieval']['hit@5']['total']} "
            f"({sm['retrieval']['hit@5']['rate'] * 100:.1f}%) | "
            f"MRR={sm['retrieval']['mrr']:.3f} | "
            f"correct={sm['correctness']['correct']['count']}/{sm['correctness']['correct']['total']} | "
            f"p50={sm['latency_ms']['p50']}ms | tokens={sm['tokens']['total']}"
        )
    if all_m.get("cost_note"):
        print(all_m["cost_note"])
    else:
        print(f"Estimated cost: ${all_m['cost_usd']:.6f}")

    return out_path


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run RAG evaluation harness")
    parser.add_argument("--label", required=True, help="Result label (writes eval/results/<label>.json)")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override rag/config.py setting as key=value (repeatable)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore existing checkpoint and re-evaluate all rows",
    )
    args = parser.parse_args(argv)

    try:
        run_evaluation(args.label, overrides=args.overrides, fresh=args.fresh)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
