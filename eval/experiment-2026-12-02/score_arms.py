#!/usr/bin/env python3
"""Score the four-arm predictions and compute paired bootstrap intervals."""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
GRADER_PATH = REPO / "eval/grade_answers.py"
QUESTION_FILES = {
    "dev": (REPO / "eval/questions.v3.jsonl", "dev"),
    "holdout": (REPO / "eval/holdout.v4.jsonl", "test"),
    "fresh": (REPO / "eval/fresh.v3.jsonl", "fresh"),
}


def load_grader():
    spec = importlib.util.spec_from_file_location("nextlab_grade", GRADER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load_questions(split: str) -> list[dict[str, Any]]:
    path, row_split = QUESTION_FILES[split]
    rows = read_jsonl(path)
    return [row for row in rows if row.get("split") == row_split]


def primary(row: dict[str, Any]) -> int:
    if not row.get("correct"):
        return 0
    if row.get("answerable") and row.get("citation_valid") is False:
        return 0
    return 1


def bootstrap_ci(diffs: list[int], rng: random.Random, reps: int = 10000) -> tuple[float, float, float]:
    if not diffs:
        return 0.0, 0.0, 0.0
    means = []
    n = len(diffs)
    for _ in range(reps):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return statistics.mean(diffs), means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base-variant", default="base")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    grader = load_grader()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    per_variant: dict[tuple[str, str, str], dict[str, Any]] = {}
    rows_by_variant: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    for path in sorted(args.predictions_dir.glob("*__*__*.jsonl")):
        variant, split, arm = path.stem.split("__")
        if split not in QUESTION_FILES or arm not in ("closed", "rag"):
            continue
        predictions = read_jsonl(path)
        questions = load_questions(split)
        answers = [
            {
                "qid": row["qid"],
                "status": row.get("status", "ok"),
                "answer": row.get("answer", ""),
                "sources": row.get("sources", []),
            }
            for row in predictions
        ]
        result = grader.grade_rows(questions, answers)
        scores_path = args.out_dir / f"{variant}__{split}__{arm}.json"
        scores_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        scored = {str(row["qid"]): row for row in result["rows"]}
        rows_by_variant[(variant, split, arm)] = scored
        answerable = [row for row in result["rows"] if row["answerable"]]
        unanswerable = [row for row in result["rows"] if not row["answerable"]]
        cited = [row for row in answerable if row.get("citation_valid") is not None]
        per_variant[(variant, split, arm)] = {
            "variant": variant,
            "split": split,
            "arm": arm,
            "n": result["summary"]["n_questions"],
            "scored": result["summary"]["n_scored"],
            "errors": result["summary"]["errors_total"],
            "answerable_correct": result["summary"]["answerable_correct"],
            "answerable_n": result["summary"]["n_answerable_scored"],
            "answerable_rate": result["summary"]["answerable_rate"],
            "strict_overall_rate": result["summary"]["strict_overall_rate"],
            "unanswerable_refused": result["summary"]["unanswerable_correct"],
            "unanswerable_n": result["summary"]["n_unanswerable_scored"],
            "unanswerable_rate": result["summary"]["unanswerable_rate"],
            "primary_correct": sum(primary(row) for row in result["rows"]),
            "primary_n": len(result["rows"]),
            "primary_rate": (
                sum(primary(row) for row in result["rows"]) / len(result["rows"])
                if result["rows"]
                else 0.0
            ),
            "citation_valid": result["summary"]["citation_valid"],
            "citation_valid_n": result["summary"]["citation_valid_n"],
            "citation_gold_overlap": result["summary"]["citation_gold_overlap"],
            "citation_gold_overlap_n": result["summary"]["citation_gold_overlap_n"],
        }

    # Paired bootstrap against the base variant for the same split and arm.
    comparisons = []
    variants = sorted({variant for variant, _, _ in per_variant})
    for split in QUESTION_FILES:
        for arm in ("closed", "rag"):
            base_rows = rows_by_variant.get((args.base_variant, split, arm), {})
            if not base_rows:
                continue
            for variant in variants:
                if variant == args.base_variant:
                    continue
                rows = rows_by_variant.get((variant, split, arm), {})
                common = sorted(set(base_rows) & set(rows))
                if not common:
                    continue
                diffs = [primary(rows[qid]) - primary(base_rows[qid]) for qid in common]
                mean, lo, hi = bootstrap_ci(diffs, rng, args.bootstrap)
                comparisons.append(
                    {
                        "variant": variant,
                        "split": split,
                        "arm": arm,
                        "n_paired": len(common),
                        "mean_delta": mean,
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "significant": lo > 0 or hi < 0,
                    }
                )

    summary = {
        "predictions_dir": str(args.predictions_dir),
        "base_variant": args.base_variant,
        "variants": [per_variant[key] for key in sorted(per_variant)],
        "paired_vs_base": comparisons,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# Next Lab four-arm experiment",
        "",
        "Primary = correct required facts and, for RAG answers, a structurally valid citation. Refusals count only on unanswerable items.",
        "",
        "| Variant | Split | Arm | Primary | Answerable | Unanswerable refusals | Strict overall | Cite valid | Cite gold |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in sorted(per_variant):
        row = per_variant[key]
        lines.append(
            f"| {row['variant']} | {row['split']} | {row['arm']} | {row['primary_correct']}/{row['primary_n']} "
            f"({row['primary_rate']:.1%}) | {row['answerable_correct']}/{row['answerable_n']} "
            f"({row['answerable_rate']:.1%}) | {row['unanswerable_refused']}/{row['unanswerable_n']} "
            f"| {row['strict_overall_rate']:.1%} | {row['citation_valid']}/{row['citation_valid_n']} "
            f"| {row['citation_gold_overlap']}/{row['citation_gold_overlap_n']} |"
        )
    lines.extend(
        [
            "",
            "## Paired comparison vs base",
            "",
            "| Variant | Split | Arm | n | Mean delta | 95% CI | Significant |",
            "| --- | --- | --- | ---: | ---: | --- | --- |",
        ]
    )
    for row in comparisons:
        lines.append(
            f"| {row['variant']} | {row['split']} | {row['arm']} | {row['n_paired']} | {row['mean_delta']:+.3f} "
            f"| [{row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}] | {'yes' if row['significant'] else 'no'} |"
        )
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((args.out_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
