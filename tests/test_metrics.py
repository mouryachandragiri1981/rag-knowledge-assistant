import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from eval.metrics import (
    check_cited_pages,
    compute_cost_usd,
    compute_metrics_by_split,
    compute_retrieval_metrics,
    is_abstention,
    judge_correctness,
    judge_faithfulness,
    percentile,
)
from rag.config import MODEL_PRICES_PER_1M, Settings
from rag.retrieval import Chunk


def _chunk(file: str, page: str, text: str = "sample") -> Chunk:
    return Chunk(chunk_id=f"{file}:{page}", text=text, score=0.9, file=file, page=page)


def _mock_judge_response(payload: dict, prompt_tokens: int = 30, completion_tokens: int = 12):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        ),
    )


def test_retrieval_metrics_with_string_page_labels():
    gold = [{"file": "doc.pdf", "page": "iv"}]
    chunks = [
        _chunk("doc.pdf", "1"),
        _chunk("doc.pdf", "ii"),
        _chunk("doc.pdf", "iv"),
    ]
    res = compute_retrieval_metrics(chunks, gold)
    assert res == {"hit@1": 0.0, "hit@3": 1.0, "hit@5": 1.0, "mrr": pytest.approx(1 / 3)}

    hit_first = compute_retrieval_metrics([_chunk("doc.pdf", "iv")], gold)
    assert hit_first == {"hit@1": 1.0, "hit@3": 1.0, "hit@5": 1.0, "mrr": 1.0}

    miss = compute_retrieval_metrics([_chunk("other.pdf", "iv")], gold)
    assert miss == {"hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "mrr": 0.0}


def test_abstention_detection():
    assert is_abstention("I don't have enough information on that.") is True
    assert is_abstention("i don't have enough information to answer") is True
    assert is_abstention("") is True
    assert is_abstention("   \n ") is True
    assert is_abstention(None) is True
    assert is_abstention("RAG stands for Retrieval-Augmented Generation.") is False


def test_non_llm_cited_page_check():
    chunks = [_chunk("a.pdf", "2"), _chunk("a.pdf", "iv")]
    ok = check_cited_pages("As shown on Page 2 and p. iv, this works.", chunks)
    assert ok["cited_pages"] == ["2", "iv"]
    assert ok["invalid_cited_pages"] == []
    assert ok["all_cited_pages_valid"] is True

    bad = check_cited_pages("See Page 99 for details.", chunks)
    assert bad["invalid_cited_pages"] == ["99"]
    assert bad["all_cited_pages_valid"] is False


def test_judge_correctness_uses_judge_model_and_temp_zero():
    cfg = Settings(llm_model="openai/gpt-oss-20b", judge_model="openai/gpt-oss-120b")
    client = MagicMock()
    client.chat.completions.create.return_value = _mock_judge_response(
        {"verdict": "partial", "reason": "Missed one point."}
    )

    out = judge_correctness(
        "What is RAG?", "Retrieval + generation.", "It uses retrieval.", client=client, settings=cfg
    )
    assert out["verdict"] == "partial"
    assert out["model"] == "openai/gpt-oss-120b"
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "openai/gpt-oss-120b"
    assert kwargs["temperature"] == 0.0


def test_judge_requires_different_model_from_answering_model():
    cfg = Settings(llm_model="same/model", judge_model="same/model")
    with pytest.raises(ValueError, match="differ"):
        judge_correctness("q", "a", "b", client=MagicMock(), settings=cfg)


def test_faithfulness_uses_only_context_k_chunks_and_skips_abstention():
    cfg = Settings(context_k=2, llm_model="openai/gpt-oss-20b", judge_model="openai/gpt-oss-120b")
    client = MagicMock()
    client.chat.completions.create.return_value = _mock_judge_response(
        {
            "claims": [
                {"claim": "Fact A", "supported": True},
                {"claim": "Fact B", "supported": False},
            ]
        }
    )
    chunks = [
        _chunk("d.pdf", "1", "CTX_ONE"),
        _chunk("d.pdf", "2", "CTX_TWO"),
        _chunk("d.pdf", "3", "CTX_THREE_MUST_NOT_BE_SENT"),
    ]

    faith = judge_faithfulness("q", "Fact A and Fact B.", chunks, client=client, settings=cfg)
    assert faith["skipped"] is False
    assert faith["total_claims"] == 2
    assert faith["unsupported_claims"] == 1
    assert faith["unsupported_claim_rate"] == 0.5

    sent_prompt = client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "CTX_ONE" in sent_prompt
    assert "CTX_TWO" in sent_prompt
    assert "CTX_THREE_MUST_NOT_BE_SENT" not in sent_prompt

    # Abstention skips judge entirely
    client.reset_mock()
    skipped = judge_faithfulness(
        "q", "I don't have enough information on that.", chunks, client=client, settings=cfg
    )
    assert skipped["skipped"] is True
    assert skipped["unsupported_claim_rate"] is None
    client.chat.completions.create.assert_not_called()


def test_prices_default_to_none_and_cost_not_computed():
    assert MODEL_PRICES_PER_1M["openai/gpt-oss-20b"] is None
    assert MODEL_PRICES_PER_1M["openai/gpt-oss-120b"] is None

    cost, note = compute_cost_usd(
        {"openai/gpt-oss-20b": {"prompt_tokens": 1000, "completion_tokens": 500}},
        MODEL_PRICES_PER_1M,
    )
    assert cost is None
    assert note == "cost not computed: price not set"

    explicit_cost, explicit_note = compute_cost_usd(
        {"openai/gpt-oss-20b": {"prompt_tokens": 1_000_000, "completion_tokens": 500_000}},
        {"openai/gpt-oss-20b": {"prompt": 0.5, "completion": 1.0}},
    )
    assert explicit_note is None
    assert explicit_cost == pytest.approx(1.0)


def test_percentile_and_split_metrics():
    assert percentile([10, 20, 30, 40], 50) == pytest.approx(25.0)
    assert percentile([10, 20, 30, 40], 95) == pytest.approx(38.5)

    rows = [
        {
            "id": "q1",
            "split": "dev",
            "answerable": True,
            "abstained": False,
            "retrieval": {"hit@1": 1.0, "hit@3": 1.0, "hit@5": 1.0, "mrr": 1.0},
            "correctness": {"verdict": "correct"},
            "faithfulness": {"skipped": False, "total_claims": 2, "unsupported_claims": 0},
            "citation_check": {"cited_pages": ["1"], "all_cited_pages_valid": True},
            "latency_ms": 100.0,
            "generation_model": "openai/gpt-oss-20b",
            "generation_prompt_tokens": 100,
            "generation_completion_tokens": 20,
            "judge_model": "openai/gpt-oss-120b",
            "judge_prompt_tokens": 50,
            "judge_completion_tokens": 10,
        },
        {
            "id": "q2",
            "split": "test",
            "answerable": True,
            "abstained": True,
            "retrieval": {"hit@1": 0.0, "hit@3": 0.0, "hit@5": 1.0, "mrr": 0.25},
            "correctness": {"verdict": "wrong"},
            "faithfulness": {"skipped": True, "total_claims": 0, "unsupported_claims": 0},
            "citation_check": {"cited_pages": [], "all_cited_pages_valid": True},
            "latency_ms": 200.0,
            "generation_model": "openai/gpt-oss-20b",
            "generation_prompt_tokens": 80,
            "generation_completion_tokens": 10,
            "judge_model": "openai/gpt-oss-120b",
            "judge_prompt_tokens": 0,
            "judge_completion_tokens": 0,
        },
        {
            "id": "q3",
            "split": "test",
            "answerable": False,
            "abstained": True,
            "retrieval": {"hit@1": None, "hit@3": None, "hit@5": None, "mrr": None},
            "correctness": None,
            "faithfulness": {"skipped": True, "total_claims": 0, "unsupported_claims": 0},
            "citation_check": {"cited_pages": [], "all_cited_pages_valid": True},
            "latency_ms": 150.0,
            "generation_model": "openai/gpt-oss-20b",
            "generation_prompt_tokens": 70,
            "generation_completion_tokens": 10,
            "judge_model": "openai/gpt-oss-120b",
            "judge_prompt_tokens": 0,
            "judge_completion_tokens": 0,
        },
    ]

    by_split = compute_metrics_by_split(rows, model_prices_per_1m=MODEL_PRICES_PER_1M)
    assert by_split["dev"]["total_questions"] == 1
    assert by_split["dev"]["retrieval"]["hit@1"] == {"count": 1, "total": 1, "rate": 1.0}
    assert by_split["test"]["total_questions"] == 2
    assert by_split["test"]["answerable_questions"] == 1
    assert by_split["test"]["unanswerable_questions"] == 1
    assert by_split["test"]["abstention"]["unanswerable_abstained"] == {
        "count": 1,
        "total": 1,
        "rate": 1.0,
    }
    assert by_split["test"]["abstention"]["answerable_wrongly_refused"] == {
        "count": 1,
        "total": 1,
        "rate": 1.0,
    }
    assert by_split["all"]["total_questions"] == 3
    assert by_split["all"]["cost_usd"] is None
    assert by_split["all"]["cost_note"] == "cost not computed: price not set"
