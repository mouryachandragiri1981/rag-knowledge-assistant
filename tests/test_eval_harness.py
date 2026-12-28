import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import fitz
import pytest

from eval.audit_judge import build_audit_markdown, score_audit_markdown
from eval.compare import format_comparison
from eval.llm_client import CachedGroqClient
from eval.run_eval import apply_overrides, run_evaluation
from rag.config import Settings
from rag.retrieval import Chunk
from scripts.draft_questions import draft_questions
from scripts.grep_corpus import grep_corpus


class FakeRateLimitError(Exception):
    def __init__(self, status_code: int = 429):
        super().__init__("rate limit")
        self.status_code = status_code


def _groq_resp(text: str, pt: int = 10, ct: int = 5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct),
    )


def _create_pdf(path: Path, pages: list[str]) -> None:
    doc = fitz.open()
    for text in pages:
        p = doc.new_page()
        p.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def test_cached_groq_client_cache_hit_and_429_backoff(tmp_path):
    sleeps: list[float] = []
    now = [100.0]

    def fake_monotonic():
        return now[0]

    def fake_sleep(sec: float):
        sleeps.append(sec)
        now[0] += sec

    raw = MagicMock()
    raw.chat.completions.create.side_effect = [
        FakeRateLimitError(429),
        FakeRateLimitError(429),
        _groq_resp("cached reply", pt=22, ct=11),
    ]

    client = CachedGroqClient(
        raw_client=raw,
        cache_dir=tmp_path / "cache",
        min_delay_s=1.0,
        max_retries=3,
        backoff_base_s=2.0,
        monotonic_fn=fake_monotonic,
        sleep_fn=fake_sleep,
    )

    msgs = [{"role": "user", "content": "hello"}]
    r1 = client.chat.completions.create(
        model="openai/gpt-oss-20b", messages=msgs, temperature=0.1, max_tokens=100
    )
    assert r1.choices[0].message.content == "cached reply"
    assert raw.chat.completions.create.call_count == 3
    # Backoff 2.0 (attempt 0), 4.0 (attempt 1); note pacing sleeps 1.0 before retry too
    assert 2.0 in sleeps
    assert 4.0 in sleeps

    # Second identical call must hit disk cache with zero additional raw calls or sleeps
    prev_sleeps = len(sleeps)
    r2 = client.chat.completions.create(
        model="openai/gpt-oss-20b", messages=msgs, temperature=0.1, max_tokens=100
    )
    assert r2.choices[0].message.content == "cached reply"
    assert r2.usage.prompt_tokens == 22
    assert raw.chat.completions.create.call_count == 3
    assert len(sleeps) == prev_sleeps
    assert client.cache_hits == 1
    assert client.cache_misses == 1


def test_apply_overrides():
    base = Settings()
    updated = apply_overrides(
        base, ["top_k=8", "chunk_size=256", "llm_temperature=0.0", "LLM_MODEL=custom/m"]
    )
    assert updated.top_k == 8
    assert updated.chunk_size == 256
    assert updated.llm_temperature == 0.0
    assert updated.llm_model == "custom/m"

    with pytest.raises(ValueError, match="Unknown setting"):
        apply_overrides(base, ["does_not_exist=1"])

    with pytest.raises(ValueError, match="expected key=value"):
        apply_overrides(base, ["missing_equals"])


def test_run_eval_refuses_missing_golden(tmp_path):
    cfg = Settings(
        eval_corpus_path=str(tmp_path / "corpus"),
        eval_golden_path=str(tmp_path / "golden.jsonl"),
        eval_results_dir=str(tmp_path / "results"),
        eval_chroma_path=str(tmp_path / ".chroma"),
    )
    with pytest.raises(FileNotFoundError, match="golden.jsonl"):
        run_evaluation("baseline", settings=cfg)


def test_run_eval_resume_and_isolated_pipeline(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _create_pdf(corpus / "doc.pdf", ["Retrieval augmented generation uses ChromaDB."])

    golden = tmp_path / "golden.jsonl"
    rows = [
        {
            "id": "q1",
            "question": "What does RAG use?",
            "type": "factoid",
            "split": "dev",
            "answerable": True,
            "expected_answer": "ChromaDB",
            "gold_sources": [{"file": "doc.pdf", "page": "1"}],
        },
        {
            "id": "q2",
            "question": "What is the unknown secret?",
            "type": "unanswerable",
            "split": "test",
            "answerable": False,
            "expected_answer": "",
            "gold_sources": [],
        },
    ]
    golden.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    results_dir = tmp_path / "results"
    cfg = Settings(
        eval_corpus_path=str(corpus),
        eval_chroma_path=str(tmp_path / ".chroma"),
        eval_golden_path=str(golden),
        eval_results_dir=str(results_dir),
        eval_cache_dir=str(tmp_path / ".cache"),
        groq_min_delay_s=0.0,
    )

    # Pre-seed a checkpoint for q1 to test resume behavior
    from eval.run_eval import _config_fingerprint

    results_dir.mkdir(parents=True)
    ckpt = results_dir / "testrun.checkpoint.jsonl"
    ckpt_row = {
        "id": "q1",
        "question": "What does RAG use?",
        "type": "factoid",
        "split": "dev",
        "answerable": True,
        "expected_answer": "ChromaDB",
        "gold_sources": [{"file": "doc.pdf", "page": "1"}],
        "model_answer": "It uses ChromaDB.",
        "abstained": False,
        "retrieved_chunks": [],
        "context_chunks": [],
        "retrieval": {"hit@1": 1.0, "hit@3": 1.0, "hit@5": 1.0, "mrr": 1.0},
        "citation_check": {"cited_pages": [], "invalid_cited_pages": [], "all_cited_pages_valid": True},
        "correctness": {"verdict": "correct", "reason": "Exact", "model": cfg.judge_model, "prompt_tokens": 5, "completion_tokens": 5},
        "faithfulness": {"skipped": False, "claims": [], "total_claims": 1, "unsupported_claims": 0, "unsupported_claim_rate": 0.0, "model": cfg.judge_model, "prompt_tokens": 5, "completion_tokens": 5},
        "latency_ms": 50.0,
        "generation_model": cfg.llm_model,
        "generation_prompt_tokens": 20,
        "generation_completion_tokens": 10,
        "judge_model": cfg.judge_model,
        "judge_prompt_tokens": 10,
        "judge_completion_tokens": 10,
    }
    ckpt.write_text(
        json.dumps({"config_fingerprint": _config_fingerprint(cfg), "result": ckpt_row}) + "\n",
        encoding="utf-8",
    )

    raw_client = MagicMock()
    raw_client.chat.completions.create.return_value = _groq_resp(
        "I don't have enough information on that."
    )
    cached_client = CachedGroqClient(
        raw_client=raw_client, cache_dir=tmp_path / ".cache", min_delay_s=0.0
    )

    fake_index = MagicMock()
    with (
        patch("eval.run_eval.ingestor.ingest_documents", return_value=(fake_index, "ok")) as ingest_mock,
        patch(
            "eval.run_eval.retrieve",
            return_value=[Chunk("c1", "Retrieval augmented generation uses ChromaDB.", 0.9, "doc.pdf", "1")],
        ) as retrieve_mock,
    ):
        out_path = run_evaluation("testrun", settings=cfg, client=cached_client)

    ingest_mock.assert_called_once()
    assert ingest_mock.call_args.kwargs["data_path"] == str(corpus)
    assert ingest_mock.call_args.kwargs["chroma_path"] == str(tmp_path / ".chroma")
    assert ingest_mock.call_args.kwargs["chroma_mode"] == "persistent"
    # q1 resumed from checkpoint, so retrieve only called once (for q2)!
    assert retrieve_mock.call_count == 1

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["label"] == "testrun"
    assert set(saved["metrics"].keys()) == {"dev", "test", "all"}
    assert saved["metrics"]["all"]["total_questions"] == 2
    assert saved["metrics"]["test"]["abstention"]["unanswerable_abstained"]["count"] == 1
    assert not ckpt.exists()


def test_compare_prints_counts_percentages_flips_and_warning():
    def _make_run(label: str, hit1: int, corr: str, ans_hit5: float):
        return {
            "label": label,
            "metrics": {
                "all": {
                    "retrieval": {
                        "hit@1": {"count": hit1, "total": 2, "rate": hit1 / 2},
                        "hit@3": {"count": 2, "total": 2, "rate": 1.0},
                        "hit@5": {"count": 2, "total": 2, "rate": 1.0},
                        "mrr": 0.75,
                    },
                    "correctness": {
                        "correct": {"count": 1 if corr == "correct" else 0, "total": 1, "rate": 1.0 if corr == "correct" else 0.0},
                        "partial": {"count": 0, "total": 1, "rate": 0.0},
                        "wrong": {"count": 0 if corr == "correct" else 1, "total": 1, "rate": 0.0 if corr == "correct" else 1.0},
                    },
                    "faithfulness": {
                        "unsupported_claims": 0,
                        "total_claims": 2,
                        "cited_pages_valid": {"count": 1, "total": 1, "rate": 1.0},
                    },
                    "abstention": {
                        "unanswerable_abstained": {"count": 1, "total": 1, "rate": 1.0},
                        "answerable_wrongly_refused": {"count": 0, "total": 1, "rate": 0.0},
                    },
                    "latency_ms": {"p50": 100.0, "p95": 150.0},
                    "tokens": {"total": 200},
                    "cost_usd": None,
                }
            },
            "results": [
                {
                    "id": "q1",
                    "question": "What is X?",
                    "split": "dev",
                    "retrieval": {"hit@5": ans_hit5},
                    "correctness": {"verdict": corr},
                    "abstained": False,
                }
            ],
        }

    md = format_comparison(_make_run("base", 1, "wrong", 0.0), _make_run("new", 2, "correct", 1.0))
    assert "1/2 (50.0%)" in md
    assert "2/2 (100.0%)" in md
    assert "q1" in md
    assert "correctness: wrong -> correct" in md
    assert "10 percentage points" in md


def test_audit_judge_sample_and_score():
    results_data = {
        "label": "baseline",
        "results": [
            {
                "id": "q1",
                "split": "dev",
                "question": "Q1?",
                "expected_answer": "A1",
                "model_answer": "A1",
                "context_chunks": [{"file": "d.pdf", "page": "1", "text": "A1 context"}],
                "correctness": {"verdict": "correct", "reason": "Matches"},
            },
            {
                "id": "q2",
                "split": "test",
                "question": "Q2?",
                "expected_answer": "A2",
                "model_answer": "Wrong",
                "context_chunks": [{"file": "d.pdf", "page": "2", "text": "A2 context"}],
                "correctness": {"verdict": "partial", "reason": "Incomplete"},
            },
        ],
    }

    sheet = build_audit_markdown(results_data, n=20, seed=42)
    assert "- **My verdict:** " in sheet

    filled = sheet.replace("- **My verdict:** \n", "- **My verdict:** correct\n", 1).replace(
        "- **My verdict:** \n", "- **My verdict:** wrong\n", 1
    )
    score = score_audit_markdown(filled)
    assert score["filled"] == 2
    assert score["agreements"] == 1
    assert score["rate"] == pytest.approx(0.5)


def test_draft_questions_never_drafts_unanswerable_and_grep_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _create_pdf(
        corpus / "notes.pdf",
        ["SentenceTransformers produces dense embeddings for semantic retrieval across documents. " * 3],
    )

    hits = grep_corpus("dense embeddings", corpus)
    assert hits == [
        {
            "file": "notes.pdf",
            "page": "1",
            "snippet": hits[0]["snippet"],
        }
    ]
    assert "dense embeddings" in hits[0]["snippet"]

    raw_client = MagicMock()
    raw_client.chat.completions.create.return_value = _groq_resp(
        json.dumps(
            {
                "candidates": [
                    {
                        "question": "What produces dense embeddings?",
                        "type": "factoid",
                        "expected_answer": "SentenceTransformers",
                    },
                    {
                        "question": "Unanswerable should be dropped",
                        "type": "unanswerable",
                        "expected_answer": "",
                    },
                ]
            }
        )
    )
    draft_path = tmp_path / "golden_draft.jsonl"
    drafts = draft_questions(corpus, draft_path, client=raw_client)
    assert len(drafts) == 1
    assert drafts[0]["type"] == "factoid"
    assert drafts[0]["gold_sources"] == [{"file": "notes.pdf", "page": "1"}]

    with pytest.raises(ValueError, match="golden.jsonl"):
        draft_questions(corpus, tmp_path / "golden.jsonl", client=raw_client)
