#!/usr/bin/env python3
"""Prepare fixed retrieval sources for the 4-arm generation experiment.

This uses dense plus BM25 RRF with no cross-encoder reranker so the generation
arms see identical, cheap retrieval. The production reranker is intentionally
disabled; document that limit with the experiment results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from nextlab_rag.answering import _source_records  # noqa: E402
from nextlab_rag.indexing import EMBEDDING_MODEL, _load_embedder, search_corpus  # noqa: E402


def question_file(split: str) -> Path:
    if split == "fresh":
        return REPO / "eval/fresh.v3.jsonl"
    if split == "holdout":
        return REPO / "eval/holdout.v4.jsonl"
    return REPO / "eval/questions.v3.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "fresh", "holdout"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    path = question_file(args.split)
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    filter_split = "test" if args.split == "holdout" else args.split
    rows = [row for row in rows if row.get("split") == filter_split]
    embedder = _load_embedder(EMBEDDING_MODEL, REPO / ".rag/cache")
    prepared = {}
    for index, row in enumerate(rows, 1):
        hits = search_corpus(
            row["question"],
            REPO,
            model_name=EMBEDDING_MODEL,
            embedder=embedder,
            limit=args.limit,
            rerank=False,
        )
        prepared[row["qid"]] = {
            "qid": row["qid"],
            "question": row["question"],
            "question_type": row.get("question_type"),
            "answer": row.get("answer"),
            "answerable": bool(row.get("answerable")),
            "gold_chunk_ids": row.get("gold_chunk_ids", []),
            "sources": _source_records(hits),
        }
        if index % 10 == 0 or index == len(rows):
            print(f"{index}/{len(rows)} {row['qid']}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "questions": str(path),
        "question_hash": hashlib.sha256(path.read_bytes()).hexdigest(),
        "split": args.split,
        "retrieval": {"mode": "dense+bm25-rrf", "rerank": False, "limit": args.limit},
        "items": prepared,
    }
    (args.out_dir / "prepared.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("wrote", len(prepared), "rows to", args.out_dir / "prepared.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
