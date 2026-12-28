"""Human audit workflow for checking LLM-as-judge accuracy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def build_audit_markdown(
    results_data: dict[str, Any],
    *,
    n: int = 20,
    seed: int | None = None,
) -> str:
    """Sample up to n judged rows and render a markdown audit sheet."""
    candidates = [
        r
        for r in results_data.get("results", [])
        if r.get("correctness") and r["correctness"].get("verdict")
    ]
    rng = random.Random(seed)
    sample_size = min(n, len(candidates))
    sampled = rng.sample(candidates, sample_size)

    lines = [
        "# Judge Audit Sheet",
        "",
        f"Source results: `{results_data.get('label', 'unknown')}` ({sample_size} sampled rows)",
        "Fill in `My verdict:` with `correct`, `partial`, or `wrong`, then run `python eval/audit_judge.py score`.",
        "",
    ]

    for idx, row in enumerate(sampled, start=1):
        ctx_parts = []
        for c in row.get("context_chunks", []):
            snippet = str(c.get("text", "")).replace("\n", " ")[:300]
            ctx_parts.append(f"[{c.get('file')} p.{c.get('page')}] {snippet}")
        context_excerpt = " | ".join(ctx_parts) if ctx_parts else "(none)"

        corr = row["correctness"]
        lines.extend(
            [
                f"## {idx}. {row['id']} ({row.get('split', '?')})",
                f"- **Question:** {row['question']}",
                f"- **Expected answer:** {row['expected_answer']}",
                f"- **Model answer:** {row['model_answer']}",
                f"- **Context excerpt:** {context_excerpt}",
                f"- **Judge verdict:** {corr['verdict']}",
                f"- **Judge reason:** {corr.get('reason', '')}",
                "- **My verdict:** ",
                "",
            ]
        )

    return "\n".join(lines)


def score_audit_markdown(markdown_text: str) -> dict[str, Any]:
    """Parse filled audit markdown and compute judge/human agreement."""
    judge_matches = re.findall(
        r"^- \*\*Judge verdict:\*\*\s*(.*)$", markdown_text, flags=re.MULTILINE
    )
    my_matches = re.findall(
        r"^- \*\*My verdict:\*\*\s*(.*)$", markdown_text, flags=re.MULTILINE
    )

    total_rows = min(len(judge_matches), len(my_matches))
    filled = 0
    agreements = 0
    disagreements: list[tuple[int, str, str]] = []

    for idx in range(total_rows):
        jv = judge_matches[idx].strip().lower()
        mv = my_matches[idx].strip().lower()
        if not mv:
            continue
        filled += 1
        if jv == mv:
            agreements += 1
        else:
            disagreements.append((idx + 1, jv, mv))

    rate = (agreements / filled) if filled > 0 else 0.0
    return {
        "total_rows": total_rows,
        "filled": filled,
        "agreements": agreements,
        "rate": rate,
        "disagreements": disagreements,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample and score LLM judge audits")
    sub = parser.add_subparsers(dest="command", required=True)

    sample_p = sub.add_parser("sample", help="Write eval/results/judge_audit.md")
    sample_p.add_argument("--results", default="eval/results/baseline.json")
    sample_p.add_argument("--out", default="eval/results/judge_audit.md")
    sample_p.add_argument("--n", type=int, default=20)
    sample_p.add_argument("--seed", type=int, default=None)

    score_p = sub.add_parser("score", help="Score filled eval/results/judge_audit.md")
    score_p.add_argument("--audit", default="eval/results/judge_audit.md")

    args = parser.parse_args(argv)
    if args.command == "sample":
        data = json.loads(Path(args.results).read_text(encoding="utf-8"))
        md = build_audit_markdown(data, n=args.n, seed=args.seed)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote judge audit sheet to {out_path}")
        return 0

    if args.command == "score":
        text = Path(args.audit).read_text(encoding="utf-8")
        summary = score_audit_markdown(text)
        print(
            f"Agreement: {summary['agreements']}/{summary['filled']} "
            f"({summary['rate'] * 100:.1f}%) "
            f"[unfilled: {summary['total_rows'] - summary['filled']}]"
        )
        for item_no, jv, mv in summary["disagreements"]:
            print(f"  Item {item_no}: judge={jv} vs mine={mv}")
        return 0

    return 1  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
