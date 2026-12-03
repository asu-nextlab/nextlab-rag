#!/usr/bin/env python3
"""Evaluate retrieval on the NextLab benchmark.

Defaults to `eval/questions.v3.jsonl`. The v3 `dev` split is active; the v3
`test` split is comparison-only and is not a clean holdout. The `fresh` split
lives in `eval/fresh.v3.jsonl`. For a clean estimate, run
`eval/holdout.v4.jsonl` with `--split test` once, after the holdout has been
reviewed.

Runs the production search path, saves one JSON row per question, and prints
hit@5, hit@10, MRR, gold coverage, and multi-hop both-chunk coverage.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nextlab_rag.indexing import EMBEDDING_MODEL, _load_embedder, search_corpus


def metrics(rows: list[dict], k: int = 10) -> dict:
    n = len(rows)
    multi = [row for row in rows if len(set(row["gold"])) > 1]

    def hit_at(limit: int) -> float:
        return sum(bool(set(row["gold"]) & set(row["hits"][:limit])) for row in rows) / n

    def recall_at(limit: int) -> float:
        return sum(len(set(row["gold"]) & set(row["hits"][:limit])) / len(set(row["gold"])) for row in rows) / n

    def both_at(limit: int) -> float:
        if not multi:
            return 0.0
        return sum(set(row["gold"]).issubset(set(row["hits"][:limit])) for row in multi) / len(multi)

    mrr = sum(
        next((1.0 / (rank + 1) for rank, chunk in enumerate(row["hits"][:k]) if chunk in row["gold"]), 0.0)
        for row in rows
    ) / n
    return {
        "n": n,
        "hit5": hit_at(5),
        "hit10": hit_at(10),
        "recall10": recall_at(10),
        "mrr": mrr,
        "multi_n": len(multi),
        "both10": both_at(10),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.v3.jsonl"))
    parser.add_argument("--split", choices=("dev", "test", "fresh"), default="dev")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-limit", type=int, default=50)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.repo_root.resolve()
    all_questions = [json.loads(line) for line in args.questions.open(encoding="utf-8")]
    questions = [
        question
        for question in all_questions
        if question["split"] == args.split and question.get("gold_chunk_ids")
    ]
    if not questions:
        parser.error(f"no {args.split!r} questions with gold chunks in {args.questions}")
    if any(question.get("comparison_only") for question in questions):
        print(
            "warning: this test split is comparison-only; it is not a clean holdout. "
            "Use eval/holdout.v4.jsonl for a new estimate.",
            file=sys.stderr,
        )
    embedder = _load_embedder(EMBEDDING_MODEL, root / ".rag" / "cache")
    rows = []
    for question in questions:
        hits = search_corpus(
            question["question"],
            root,
            model_name=EMBEDDING_MODEL,
            embedder=embedder,
            limit=args.candidate_limit,
            rerank=args.rerank,
        )
        rows.append(
            {
                "qid": question["qid"],
                "question_type": question["question_type"],
                "gold": question["gold_chunk_ids"],
                "hits": [hit["chunk_id"] for hit in hits[: args.top_k]],
                "scores": [hit.get("rerank_score") for hit in hits[: args.top_k]],
            }
        )
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["question_type"]].append(row)
    summary = {
        "split": args.split,
        "top_k": args.top_k,
        "rerank": args.rerank,
        "all": metrics(rows),
        "by_type": {key: metrics(value) for key, value in sorted(groups.items())},
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.write_text(
            json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
