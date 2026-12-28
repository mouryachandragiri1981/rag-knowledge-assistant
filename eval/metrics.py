"""Evaluation metrics and LLM-as-judge helpers."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping, Sequence

from rag.config import Settings, get_settings
from rag.retrieval import Chunk

ABSTENTION_PHRASE = "i don't have enough information"

_CITED_PAGE_RE = re.compile(
    r"\b(?:pages?|pp?\.?)\s*([A-Za-z0-9]+(?:-[A-Za-z0-9]+)?)",
    flags=re.IGNORECASE,
)

CORRECTNESS_SYSTEM_PROMPT = """You are a strict, fair evaluator grading a RAG system's answer against a reference expected answer.
Return ONLY valid JSON with keys:
- "verdict": one of "correct", "partial", or "wrong"
- "reason": brief 1-sentence explanation

Rubric:
- "correct": conveys all key facts of the expected answer accurately with no contradictions.
- "partial": captures some key facts but omits important parts or has minor inaccuracies.
- "wrong": fails to answer the question, contradicts the expected answer, or gives an irrelevant/refused answer."""

FAITHFULNESS_SYSTEM_PROMPT = """You are a strict factual verification judge.
Extract the atomic factual claims made in the model answer, then verify EACH claim against ONLY the provided context chunks.
Do not use outside knowledge. If a claim is not directly supported by the provided context, mark supported as false.
Return ONLY valid JSON with keys:
- "claims": a list of objects, each with {"claim": "<text>", "supported": true or false}"""


def is_abstention(answer_text: str | None) -> bool:
    """Detect abstention via the standard refusal phrase or an empty answer."""
    if answer_text is None:
        return True
    cleaned = answer_text.strip()
    if not cleaned:
        return True
    return ABSTENTION_PHRASE in cleaned.lower()


def _gold_source_set(gold_sources: Sequence[Mapping[str, Any]]) -> set[tuple[str, str]]:
    return {
        (str(src["file"]), str(src["page"]))
        for src in gold_sources
        if "file" in src and "page" in src
    }


def _chunk_key(chunk: Chunk | Mapping[str, Any]) -> tuple[str, str]:
    if isinstance(chunk, Mapping):
        return str(chunk["file"]), str(chunk["page"])
    return str(chunk.file), str(chunk.page)


def compute_retrieval_metrics(
    chunks: Sequence[Chunk | Mapping[str, Any]],
    gold_sources: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Compute hit@1, hit@3, hit@5, and MRR using exact string (file, page) matches."""
    gold = _gold_source_set(gold_sources)
    if not gold:
        return {"hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "mrr": 0.0}

    first_hit_rank: int | None = None
    for idx, chunk in enumerate(chunks, start=1):
        if _chunk_key(chunk) in gold:
            first_hit_rank = idx
            break

    return {
        "hit@1": 1.0 if (first_hit_rank is not None and first_hit_rank <= 1) else 0.0,
        "hit@3": 1.0 if (first_hit_rank is not None and first_hit_rank <= 3) else 0.0,
        "hit@5": 1.0 if (first_hit_rank is not None and first_hit_rank <= 5) else 0.0,
        "mrr": (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0,
    }


def extract_cited_pages(answer_text: str | None) -> list[str]:
    """Extract explicit page labels referenced in an answer (e.g. 'Page 3', 'p. 12')."""
    if not answer_text:
        return []
    seen: list[str] = []
    for match in _CITED_PAGE_RE.finditer(answer_text):
        token = match.group(1)
        if token not in seen:
            seen.append(token)
    return seen


def check_cited_pages(
    answer_text: str | None,
    retrieved_chunks: Sequence[Chunk | Mapping[str, Any]],
) -> dict[str, Any]:
    """Non-LLM check that every page cited in the answer appears in retrieved chunks."""
    cited = extract_cited_pages(answer_text)
    retrieved_pages = {str(_chunk_key(c)[1]) for c in retrieved_chunks}
    invalid = [p for p in cited if p not in retrieved_pages]
    return {
        "cited_pages": cited,
        "invalid_cited_pages": invalid,
        "all_cited_pages_valid": len(invalid) == 0,
    }


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not parse JSON object from judge response: {raw_text!r}")


def _validate_judge_model(cfg: Settings) -> None:
    if cfg.judge_model == cfg.llm_model:
        raise ValueError(
            f"judge_model ({cfg.judge_model!r}) must differ from llm_model ({cfg.llm_model!r})."
        )


def judge_correctness(
    question: str,
    expected_answer: str,
    model_answer: str,
    *,
    client: Any,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Judge answer correctness against expected_answer using JUDGE_MODEL at temp 0."""
    cfg = settings or get_settings()
    _validate_judge_model(cfg)

    user_content = (
        f"Question: {question}\n\n"
        f"Expected Answer:\n{expected_answer}\n\n"
        f"Model Answer:\n{model_answer}"
    )
    response = client.chat.completions.create(
        model=cfg.judge_model,
        messages=[
            {"role": "system", "content": CORRECTNESS_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=cfg.judge_temperature,
        max_tokens=cfg.judge_max_tokens,
    )
    raw = response.choices[0].message.content
    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

    try:
        parsed = _parse_json_object(raw)
        verdict = str(parsed.get("verdict", "wrong")).strip().lower()
        if verdict not in {"correct", "partial", "wrong"}:
            verdict = "wrong"
        reason = str(parsed.get("reason", ""))
    except ValueError:
        verdict = "wrong"
        reason = f"Invalid judge JSON: {raw[:200]}"

    return {
        "verdict": verdict,
        "reason": reason,
        "model": cfg.judge_model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def judge_faithfulness(
    question: str,
    model_answer: str,
    context_chunks: Sequence[Chunk | Mapping[str, Any]],
    *,
    client: Any,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Check answer claims against ONLY the context chunks sent to the LLM."""
    cfg = settings or get_settings()
    _validate_judge_model(cfg)

    if is_abstention(model_answer):
        return {
            "skipped": True,
            "reason": "abstention",
            "claims": [],
            "total_claims": 0,
            "unsupported_claims": 0,
            "unsupported_claim_rate": None,
            "model": cfg.judge_model,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

    # Only use the exact chunks sent to the answering LLM (first context_k).
    sent_chunks = list(context_chunks)[: cfg.context_k]
    formatted_context = "\n\n".join(
        chunk["text"] if isinstance(chunk, Mapping) else chunk.text
        for chunk in sent_chunks
    )
    user_content = (
        f"Context Sent to Model:\n{formatted_context}\n\n"
        f"Question: {question}\n\n"
        f"Model Answer:\n{model_answer}"
    )

    response = client.chat.completions.create(
        model=cfg.judge_model,
        messages=[
            {"role": "system", "content": FAITHFULNESS_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=cfg.judge_temperature,
        max_tokens=cfg.judge_max_tokens,
    )
    raw = response.choices[0].message.content
    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

    claims_out: list[dict[str, Any]] = []
    try:
        parsed = _parse_json_object(raw)
        raw_claims = parsed.get("claims", [])
        if isinstance(raw_claims, list):
            for item in raw_claims:
                if isinstance(item, Mapping):
                    claims_out.append(
                        {
                            "claim": str(item.get("claim", "")),
                            "supported": bool(item.get("supported", False)),
                        }
                    )
    except ValueError:
        claims_out = []

    total_claims = len(claims_out)
    unsupported = sum(1 for c in claims_out if not c["supported"])
    rate = (unsupported / total_claims) if total_claims > 0 else 0.0

    return {
        "skipped": False,
        "claims": claims_out,
        "total_claims": total_claims,
        "unsupported_claims": unsupported,
        "unsupported_claim_rate": rate,
        "model": cfg.judge_model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a sequence of floats."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def compute_cost_usd(
    tokens_by_model: Mapping[str, Mapping[str, int]],
    model_prices_per_1m: Mapping[str, Mapping[str, float] | None],
) -> tuple[float | None, str | None]:
    """Compute total USD cost from token counts and price table, or explain why missing."""
    total = 0.0
    for model_name, counts in tokens_by_model.items():
        pt = int(counts.get("prompt_tokens", 0))
        ct = int(counts.get("completion_tokens", 0))
        if pt == 0 and ct == 0:
            continue
        price = model_prices_per_1m.get(model_name)
        if price is None or "prompt" not in price or "completion" not in price:
            return None, "cost not computed: price not set"
        total += (pt * float(price["prompt"]) + ct * float(price["completion"])) / 1_000_000.0
    return round(total, 6), None


def aggregate_split_metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_prices_per_1m: Mapping[str, Mapping[str, float] | None] | None = None,
) -> dict[str, Any]:
    """Aggregate all retrieval, correctness, faithfulness, abstention, latency, and cost metrics."""
    prices = model_prices_per_1m if model_prices_per_1m is not None else {}

    answerable = [r for r in rows if r.get("answerable", True)]
    unanswerable = [r for r in rows if not r.get("answerable", True)]

    n_ans = len(answerable)
    n_unans = len(unanswerable)

    def _sum_ret(key: str) -> float:
        return sum(float(r.get("retrieval", {}).get(key, 0.0)) for r in answerable)

    hit1_count = int(round(_sum_ret("hit@1")))
    hit3_count = int(round(_sum_ret("hit@3")))
    hit5_count = int(round(_sum_ret("hit@5")))
    mrr_mean = (_sum_ret("mrr") / n_ans) if n_ans else 0.0

    # Abstention
    unans_abstained = sum(1 for r in unanswerable if r.get("abstained"))
    ans_wrongly_refused = sum(1 for r in answerable if r.get("abstained"))

    # Correctness (answerable rows)
    judged_ans = [
        r for r in answerable if r.get("correctness", {}).get("verdict") in {"correct", "partial", "wrong"}
    ]
    n_corr = len(judged_ans)
    correct_count = sum(
        1 for r in judged_ans if r["correctness"]["verdict"] == "correct"
    )
    partial_count = sum(
        1 for r in judged_ans if r["correctness"]["verdict"] == "partial"
    )
    wrong_count = sum(
        1 for r in judged_ans if r["correctness"]["verdict"] == "wrong"
    )

    # Faithfulness (non-abstained rows where faithfulness ran)
    faith_rows = [
        r.get("faithfulness", {})
        for r in rows
        if not r.get("faithfulness", {}).get("skipped", True)
    ]
    total_claims = sum(int(f.get("total_claims", 0)) for f in faith_rows)
    unsupported_claims = sum(int(f.get("unsupported_claims", 0)) for f in faith_rows)
    unsupported_rate = (unsupported_claims / total_claims) if total_claims > 0 else 0.0

    # Non-LLM cited page check (for rows that actually cited pages and did not abstain)
    citation_checked = [
        r.get("citation_check", {})
        for r in rows
        if not r.get("abstained") and r.get("citation_check", {}).get("cited_pages")
    ]
    citation_valid_count = sum(
        1 for c in citation_checked if c.get("all_cited_pages_valid")
    )

    # Latency & Tokens
    latencies = [float(r.get("latency_ms", 0.0)) for r in rows]
    gen_prompt_tokens = sum(int(r.get("generation_prompt_tokens", 0)) for r in rows)
    gen_completion_tokens = sum(
        int(r.get("generation_completion_tokens", 0)) for r in rows
    )
    judge_prompt_tokens = sum(int(r.get("judge_prompt_tokens", 0)) for r in rows)
    judge_completion_tokens = sum(
        int(r.get("judge_completion_tokens", 0)) for r in rows
    )

    tokens_by_model: dict[str, dict[str, int]] = {}
    for r in rows:
        gen_model = r.get("generation_model")
        if gen_model:
            entry = tokens_by_model.setdefault(
                str(gen_model), {"prompt_tokens": 0, "completion_tokens": 0}
            )
            entry["prompt_tokens"] += int(r.get("generation_prompt_tokens", 0))
            entry["completion_tokens"] += int(r.get("generation_completion_tokens", 0))

        j_model = r.get("judge_model")
        if j_model:
            entry = tokens_by_model.setdefault(
                str(j_model), {"prompt_tokens": 0, "completion_tokens": 0}
            )
            entry["prompt_tokens"] += int(r.get("judge_prompt_tokens", 0))
            entry["completion_tokens"] += int(r.get("judge_completion_tokens", 0))

    cost_usd, cost_note = compute_cost_usd(tokens_by_model, prices)

    return {
        "total_questions": len(rows),
        "answerable_questions": n_ans,
        "unanswerable_questions": n_unans,
        "retrieval": {
            "hit@1": {"count": hit1_count, "total": n_ans, "rate": (hit1_count / n_ans) if n_ans else 0.0},
            "hit@3": {"count": hit3_count, "total": n_ans, "rate": (hit3_count / n_ans) if n_ans else 0.0},
            "hit@5": {"count": hit5_count, "total": n_ans, "rate": (hit5_count / n_ans) if n_ans else 0.0},
            "mrr": round(mrr_mean, 4),
        },
        "correctness": {
            "correct": {"count": correct_count, "total": n_corr, "rate": (correct_count / n_corr) if n_corr else 0.0},
            "partial": {"count": partial_count, "total": n_corr, "rate": (partial_count / n_corr) if n_corr else 0.0},
            "wrong": {"count": wrong_count, "total": n_corr, "rate": (wrong_count / n_corr) if n_corr else 0.0},
        },
        "faithfulness": {
            "evaluated_answers": len(faith_rows),
            "unsupported_claims": unsupported_claims,
            "total_claims": total_claims,
            "unsupported_claim_rate": round(unsupported_rate, 4),
            "cited_pages_valid": {
                "count": citation_valid_count,
                "total": len(citation_checked),
                "rate": (citation_valid_count / len(citation_checked)) if citation_checked else 1.0,
            },
        },
        "abstention": {
            "unanswerable_abstained": {
                "count": unans_abstained,
                "total": n_unans,
                "rate": (unans_abstained / n_unans) if n_unans else 0.0,
            },
            "answerable_wrongly_refused": {
                "count": ans_wrongly_refused,
                "total": n_ans,
                "rate": (ans_wrongly_refused / n_ans) if n_ans else 0.0,
            },
        },
        "latency_ms": {
            "p50": round(percentile(latencies, 50), 2),
            "p95": round(percentile(latencies, 95), 2),
        },
        "tokens": {
            "generation_prompt": gen_prompt_tokens,
            "generation_completion": gen_completion_tokens,
            "judge_prompt": judge_prompt_tokens,
            "judge_completion": judge_completion_tokens,
            "total": (
                gen_prompt_tokens
                + gen_completion_tokens
                + judge_prompt_tokens
                + judge_completion_tokens
            ),
        },
        "cost_usd": cost_usd,
        "cost_note": cost_note,
    }


def compute_metrics_by_split(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_prices_per_1m: Mapping[str, Mapping[str, float] | None] | None = None,
) -> dict[str, Any]:
    """Compute aggregate metrics separately for dev, test, and all splits."""
    dev_rows = [r for r in rows if r.get("split") == "dev"]
    test_rows = [r for r in rows if r.get("split") == "test"]
    return {
        "dev": aggregate_split_metrics(dev_rows, model_prices_per_1m=model_prices_per_1m),
        "test": aggregate_split_metrics(test_rows, model_prices_per_1m=model_prices_per_1m),
        "all": aggregate_split_metrics(rows, model_prices_per_1m=model_prices_per_1m),
    }
