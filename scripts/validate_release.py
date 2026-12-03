#!/usr/bin/env python3
"""Validate a packaged NextLab release without third-party libraries."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release" / "nextlab-corpus-v2"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_number}: {exc}") from exc


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    documents = list(read_jsonl(RELEASE / "data" / "documents.jsonl"))
    chunks = list(read_jsonl(RELEASE / "data" / "chunks.jsonl"))
    questions = list(read_jsonl(RELEASE / "benchmark" / "questions.jsonl"))
    corpus = list(read_jsonl(RELEASE / "benchmark" / "corpus.jsonl"))
    queries = list(read_jsonl(RELEASE / "benchmark" / "queries.jsonl"))

    doc_ids = {row["doc_id"] for row in documents}
    chunk_by_id = {row["chunk_id"]: row for row in chunks}
    assert len(doc_ids) == len(documents), "duplicate doc_id"
    assert len(chunk_by_id) == len(chunks), "duplicate chunk_id"
    assert all(row["doc_id"] in doc_ids for row in chunks), "orphan chunk"
    assert len(corpus) == len(chunks), "BEIR corpus count differs"
    assert {row["_id"] for row in corpus} == set(chunk_by_id), "BEIR corpus IDs differ"
    assert len(queries) == len(questions), "BEIR query count differs"

    dev_gold = {
        chunk_id
        for question in questions
        if question["split"] == "dev"
        for chunk_id in question.get("gold_chunk_ids", [])
    }
    test_gold = {
        chunk_id
        for question in questions
        if question["split"] == "test"
        for chunk_id in question.get("gold_chunk_ids", [])
    }
    assert not (dev_gold & test_gold), "dev and test share a gold chunk"
    assert all(question["qid"].startswith("h") for question in questions if question["split"] == "test"), (
        "test questions must use fresh h-prefixed IDs"
    )
    assert sum(1 for question in questions if question["split"] == "test") == 30, "test split must have 30 questions"

    for question in questions:
        for chunk_id in question.get("gold_chunk_ids", []):
            assert chunk_id in chunk_by_id, f"{question['qid']}: unknown gold chunk {chunk_id}"
        for quote in question.get("support_quotes", []):
            assert quote["quote"] in chunk_by_id[quote["chunk_id"]]["text"], (
                f"{question['qid']}: support quote missing from {quote['chunk_id']}"
            )
        assert question["split"] in {"dev", "test"}

    for split in ("dev", "test"):
        with (RELEASE / "benchmark" / "qrels" / f"{split}.tsv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        expected = {
            (question["qid"], chunk_id)
            for question in questions
            if question["split"] == split
            for chunk_id in question.get("gold_chunk_ids", [])
        }
        actual = {(row["query-id"], row["corpus-id"]) for row in rows}
        assert actual == expected, f"{split} qrels differ from gold chunks"
        assert all(row["score"] == "1" for row in rows), f"{split} qrels must use score 1"

    checksums = {}
    for line in (RELEASE / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        checksums[relative] = digest
    for relative, digest in checksums.items():
        assert sha256(RELEASE / relative) == digest, f"checksum mismatch: {relative}"

    print(
        json.dumps(
            {
                "documents": len(documents),
                "chunks": len(chunks),
                "questions": len(questions),
                "corpus": len(corpus),
                "queries": len(queries),
                "checksums": len(checksums),
                "status": "ok",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
