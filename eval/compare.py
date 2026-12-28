"""Compare two evaluation result JSON files side-by-side."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _fmt_count_pct(entry: dict[str, Any]) -> str:
    count = int(entry.get("count", 0))
    total = int(entry.get("total", 0))
    pct = (count / total * 100.0) if total else 0.0
    return f"{count}/{total} ({pct:.1f}%)"


def _fmt_faithfulness(faith: dict[str, Any]) -> str:
    unsup = int(faith.get("unsupported_claims", 0))
    total = int(faith.get("total_claims", 0))
    pct = (unsup / total * 100.0) if total else 0.0
    return f"{unsup}/{total} ({pct:.1f}%)"


def format_comparison(
    data_a: dict[str, Any],
    data_b: dict[str, Any],
    *,
    split: str = "all",
) -> str:
    """Build a markdown comparison table and list of flipped questions."""
    label_a = data_a.get("label", "A")
    label_b = data_b.get("label", "B")
    ma = data_a["metrics"][split]
    mb = data_b["metrics"][split]

    lines = [
        f"## Comparison ({split} split): `{label_a}` vs `{label_b}`",
        "",
        f"| Metric | {label_a} | {label_b} |",
        "| --- | --- | --- |",
        f"| Hit@1 (answerable) | {_fmt_count_pct(ma['retrieval']['hit@1'])} | {_fmt_count_pct(mb['retrieval']['hit@1'])} |",
        f"| Hit@3 (answerable) | {_fmt_count_pct(ma['retrieval']['hit@3'])} | {_fmt_count_pct(mb['retrieval']['hit@3'])} |",
        f"| Hit@5 (answerable) | {_fmt_count_pct(ma['retrieval']['hit@5'])} | {_fmt_count_pct(mb['retrieval']['hit@5'])} |",
        f"| MRR (answerable) | {ma['retrieval']['mrr']:.3f} | {mb['retrieval']['mrr']:.3f} |",
        f"| Correct | {_fmt_count_pct(ma['correctness']['correct'])} | {_fmt_count_pct(mb['correctness']['correct'])} |",
        f"| Partial | {_fmt_count_pct(ma['correctness']['partial'])} | {_fmt_count_pct(mb['correctness']['partial'])} |",
        f"| Wrong | {_fmt_count_pct(ma['correctness']['wrong'])} | {_fmt_count_pct(mb['correctness']['wrong'])} |",
        f"| Unsupported claims | {_fmt_faithfulness(ma['faithfulness'])} | {_fmt_faithfulness(mb['faithfulness'])} |",
        f"| Cited pages valid | {_fmt_count_pct(ma['faithfulness']['cited_pages_valid'])} | {_fmt_count_pct(mb['faithfulness']['cited_pages_valid'])} |",
        f"| Unanswerable abstained | {_fmt_count_pct(ma['abstention']['unanswerable_abstained'])} | {_fmt_count_pct(mb['abstention']['unanswerable_abstained'])} |",
        f"| Answerable wrongly refused | {_fmt_count_pct(ma['abstention']['answerable_wrongly_refused'])} | {_fmt_count_pct(mb['abstention']['answerable_wrongly_refused'])} |",
        f"| Latency p50 / p95 (ms) | {ma['latency_ms']['p50']} / {ma['latency_ms']['p95']} | {mb['latency_ms']['p50']} / {mb['latency_ms']['p95']} |",
        f"| Total tokens | {ma['tokens']['total']} | {mb['tokens']['total']} |",
    ]

    if ma.get("cost_usd") is not None and mb.get("cost_usd") is not None:
        lines.append(f"| Cost (USD) | ${ma['cost_usd']:.6f} | ${mb['cost_usd']:.6f} |")
    else:
        lines.append("| Cost (USD) | cost not computed: price not set | cost not computed: price not set |")

    rows_a = {
        str(r["id"]): r
        for r in data_a.get("results", [])
        if split == "all" or r.get("split") == split
    }
    rows_b = {
        str(r["id"]): r
        for r in data_b.get("results", [])
        if split == "all" or r.get("split") == split
    }

    flips: list[str] = []
    for qid in sorted(set(rows_a) & set(rows_b)):
        ra = rows_a[qid]
        rb = rows_b[qid]
        changes: list[str] = []

        va = (ra.get("correctness") or {}).get("verdict")
        vb = (rb.get("correctness") or {}).get("verdict")
        if va != vb:
            changes.append(f"correctness: {va} -> {vb}")

        ha = ra.get("retrieval", {}).get("hit@5")
        hb = rb.get("retrieval", {}).get("hit@5")
        if ha != hb:
            changes.append(f"hit@5: {ha} -> {hb}")

        aa = ra.get("abstained")
        ab = rb.get("abstained")
        if aa != ab:
            changes.append(f"abstained: {aa} -> {ab}")

        if changes:
            flips.append(f"- **{qid}** ({ra.get('question', '')}): " + "; ".join(changes))

    lines.append("")
    lines.append("### Flipped Questions")
    if flips:
        lines.extend(flips)
    else:
        lines.append("- None")

    lines.append("")
    lines.append(
        "> **Warning:** With ~50 questions, differences under ~10 percentage points may be noise."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two eval result JSON files")
    parser.add_argument("file_a", help="Baseline/first results JSON")
    parser.add_argument("file_b", help="Candidate/second results JSON")
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    args = parser.parse_args(argv)

    data_a = json.loads(Path(args.file_a).read_text(encoding="utf-8"))
    data_b = json.loads(Path(args.file_b).read_text(encoding="utf-8"))
    print(format_comparison(data_a, data_b, split=args.split))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
