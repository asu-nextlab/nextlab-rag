#!/usr/bin/env python3
"""Check the active fresh set for gold-evidence overlap with training data.

The check compares every gold chunk and gold document in ``eval/fresh.v3.jsonl``
with every gold chunk and gold document in ``training/data/**/*.jsonl``. That
includes the active training pair and every quarantined training file.

A shared gold chunk is a hard failure: the training row contains the exact
evidence used to grade the fresh question. A shared gold document is printed as
a warning because a document can support different facts, but it is still a
contamination risk for fine-tuned comparisons.

Training rows normally carry ``meta.gold_chunk_ids``. The older dev-derived
rows do not, so their qid is resolved through the matching eval row.

Usage:
    python3 eval/fixes-2026-12-02/validate_fresh_independence.py

Exit codes:
    0  no gold chunk overlap (gold document overlaps may still be printed)
    1  one or more gold chunk overlaps
    2  an input file is missing or malformed
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRESH = ROOT / "eval/fresh.v3.jsonl"
EVAL_FILES = [
    ROOT / "eval/questions.v3.jsonl",
    ROOT / "eval/fresh.v3.jsonl",
    ROOT / "eval/holdout.v4.jsonl",
]
TRAINING_DIR = ROOT / "training/data"


class InputError(Exception):
    """A required file is missing or malformed."""


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise InputError(f"file not found: {path}")
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise InputError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise InputError(f"{path}:{lineno}: expected a JSON object")
            rows.append(row)
    return rows


def gold_chunks(row: dict, eval_by_qid: dict[str, dict]) -> set[str]:
    """Return gold chunk IDs, resolving old qid-only training rows."""
    meta = row.get("meta")
    if isinstance(meta, dict):
        gold = meta.get("gold_chunk_ids")
        if isinstance(gold, list):
            return {str(chunk_id) for chunk_id in gold if chunk_id}
    qid = row.get("qid")
    if isinstance(qid, str) and qid in eval_by_qid:
        return {
            str(chunk_id)
            for chunk_id in (eval_by_qid[qid].get("gold_chunk_ids") or [])
            if chunk_id
        }
    return set()


def doc_ids(row: dict, chunks: set[str]) -> set[str]:
    docs = {str(chunk_id).split("-")[0] for chunk_id in chunks if chunk_id}
    for doc_id in row.get("gold_doc_ids") or []:
        if doc_id:
            docs.add(str(doc_id))
    return docs


def build_eval_index() -> dict[str, dict]:
    by_qid: dict[str, dict] = {}
    for path in EVAL_FILES:
        for row in load_jsonl(path):
            qid = row.get("qid")
            if isinstance(qid, str) and qid:
                by_qid.setdefault(qid, row)
    return by_qid


def main() -> int:
    try:
        fresh_rows = load_jsonl(FRESH)
        eval_by_qid = build_eval_index()
        training_paths = sorted(TRAINING_DIR.glob("**/*.jsonl"))
        if not training_paths:
            raise InputError(f"no training JSONL files under {TRAINING_DIR}")
        training_rows = [
            (path, row)
            for path in training_paths
            for row in load_jsonl(path)
        ]
    except InputError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2

    chunk_overlaps: list[tuple[str, str, str, str]] = []
    doc_overlaps: list[tuple[str, str, str, str]] = []

    for fresh in fresh_rows:
        fresh_qid = str(fresh.get("qid", "<no-qid>"))
        fresh_chunks = {str(chunk_id) for chunk_id in (fresh.get("gold_chunk_ids") or [])}
        fresh_docs = doc_ids(fresh, fresh_chunks)

        for train_path, train in training_rows:
            train_qid = str(train.get("qid", "<no-qid>"))
            train_chunks = gold_chunks(train, eval_by_qid)
            train_docs = doc_ids(train, train_chunks)

            for chunk_id in sorted(fresh_chunks & train_chunks):
                chunk_overlaps.append(
                    (fresh_qid, train_path.name, train_qid, chunk_id)
                )
            for doc_id in sorted(fresh_docs & train_docs):
                doc_overlaps.append(
                    (fresh_qid, train_path.name, train_qid, doc_id)
                )

    print(f"fresh rows: {len(fresh_rows)}")
    print(f"training files: {len(training_paths)} ({len(training_rows)} rows)")
    print(f"gold chunk overlaps: {len(chunk_overlaps)}")
    print(f"gold document overlaps: {len(doc_overlaps)}")

    if doc_overlaps:
        print("WARNING: gold document overlap (warning only; not a hard failure)")
        for fresh_qid, train_file, train_qid, doc_id in doc_overlaps:
            print(
                f"  {fresh_qid} vs {train_file}:{train_qid} shares document {doc_id}"
            )

    if chunk_overlaps:
        print("FAIL: gold chunk overlap between fresh and training")
        for fresh_qid, train_file, train_qid, chunk_id in chunk_overlaps:
            print(
                f"  {fresh_qid} vs {train_file}:{train_qid} shares chunk {chunk_id}"
            )
        return 1

    print("PASS: no fresh gold chunk overlap with active or quarantined training files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
