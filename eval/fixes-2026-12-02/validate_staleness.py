#!/usr/bin/env python3
"""Revalidate every eval file against the current corpus and rerun absence checks.

This covers the v3 benchmark, fresh set, and holdout plus the retired v2.0
snapshots. It checks gold evidence, exact support quotes, two-document
multi-hop rows, required-fact presence, empty unanswerable rows, answer leakage
into the question, and exact duplicate questions.

The absence recheck preserves the original `rg -i` semantics: each pattern is
compiled case-insensitively and searched line by line in every chunk. A second
whole-chunk pass with DOTALL is reported too, so a match that spans a newline
cannot hide.

Usage:
    python3 eval/fixes-2026-12-02/validate_staleness.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = {
    row["chunk_id"]: row
    for row in (json.loads(line) for line in (ROOT / "dataset/chunks.jsonl").open(encoding="utf-8"))
}
DOCS = {
    row["doc_id"]
    for row in (json.loads(line) for line in (ROOT / "dataset/documents.jsonl").open(encoding="utf-8"))
}

FILES = [
    ("questions.v3.jsonl", True),
    ("fresh.v3.jsonl", True),
    ("holdout.v4.jsonl", True),
    ("questions.v2.0.jsonl", False),
    ("questions.jsonl", False),
    ("holdout-v2.jsonl", False),
    ("retired-test-v1.jsonl", False),
    ("questions.v1.jsonl", False),
    ("questions.v2.jsonl", False),
]


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / "eval" / name).open(encoding="utf-8") if line.strip()]


def check_file(name: str, require_required_facts: bool) -> tuple[list[str], dict]:
    rows = load(name)
    errors: list[str] = []
    stats = Counter()

    for row in rows:
        qid = row["qid"]
        answerable = bool(row["answerable"])
        stats["answerable" if answerable else "not_answerable"] += 1

        for doc_id in row["gold_doc_ids"]:
            if doc_id not in DOCS:
                errors.append(f"{name}:{qid}: gold doc {doc_id} is not in the corpus")

        for chunk_id in row["gold_chunk_ids"]:
            chunk = CHUNKS.get(chunk_id)
            if chunk is None:
                errors.append(f"{name}:{qid}: gold chunk {chunk_id} is not in the corpus")
            elif chunk["doc_id"] not in row["gold_doc_ids"]:
                errors.append(
                    f"{name}:{qid}: gold chunk {chunk_id} belongs to {chunk['doc_id']}, "
                    f"not the listed gold docs"
                )

        for quote in row.get("support_quotes") or []:
            chunk = CHUNKS.get(quote["chunk_id"])
            if chunk is None:
                errors.append(f"{name}:{qid}: support chunk {quote['chunk_id']} is not in the corpus")
            elif quote["quote"] not in chunk["text"]:
                errors.append(f"{name}:{qid}: support quote is not exact in {quote['chunk_id']}")
            if quote["chunk_id"] not in row["gold_chunk_ids"]:
                errors.append(f"{name}:{qid}: support chunk {quote['chunk_id']} is not a gold chunk")

        if row["question_type"] == "multi_hop":
            docs = {CHUNKS[c]["doc_id"] for c in row["gold_chunk_ids"] if c in CHUNKS}
            if len(docs) < 2:
                errors.append(f"{name}:{qid}: multi-hop row uses {len(docs)} document(s)")

        if require_required_facts:
            if answerable and not row.get("required_facts"):
                errors.append(f"{name}:{qid}: answerable row has empty required_facts")
            if not answerable and row["question_type"] == "unanswerable" and row.get("required_facts"):
                errors.append(f"{name}:{qid}: unanswerable row has required_facts")
        elif "required_facts" not in row:
            stats["legacy_no_required_facts"] += 1

        if row["question_type"] == "unanswerable":
            if row["gold_chunk_ids"] or row["gold_doc_ids"] or row["support_quotes"]:
                errors.append(f"{name}:{qid}: unanswerable row has gold data")
            if row.get("absence_check") is None:
                errors.append(f"{name}:{qid}: unanswerable row has no absence_check")
        elif not answerable:
            # incomplete_capture rows keep a gold chunk per eval/SPEC.md, but
            # they must not carry a required-fact rubric.
            stats["incomplete_capture"] += 1
            if row.get("required_facts"):
                errors.append(f"{name}:{qid}: non-answerable {row['question_type']} row has required_facts")

        answer = (row.get("answer") or "").strip().casefold()
        if answer and answer in row["question"].casefold():
            errors.append(f"{name}:{qid}: answer text appears in its own question")

    normalized = [re.sub(r"\s+", " ", row["question"]).strip().casefold() for row in rows]
    duplicates = {question for question, count in Counter(normalized).items() if count > 1}
    for question in sorted(duplicates):
        errors.append(f"{name}: duplicate question: {question[:90]}")

    stats["rows"] = len(rows)
    stats["gold_chunks"] = len({chunk for row in rows for chunk in row["gold_chunk_ids"]})
    stats["gold_docs"] = len({doc for row in rows for doc in row["gold_doc_ids"]})
    return errors, dict(stats)


def absence_recheck() -> tuple[list[dict], list[str]]:
    hits: list[dict] = []
    errors: list[str] = []
    for name in ("questions.v3.jsonl", "fresh.v3.jsonl", "holdout.v4.jsonl"):
        rows = load(name)
        for row in rows:
            check = row.get("absence_check")
            if not check:
                continue
            try:
                pattern = re.compile(check["query"], re.IGNORECASE)
            except re.error as exc:
                errors.append(f"{name}:{row['qid']}: invalid absence regex: {exc}")
                continue
            line_hits = []
            dotall_hits = []
            for chunk in CHUNKS.values():
                if any(pattern.search(line) for line in chunk["text"].splitlines()):
                    line_hits.append(chunk["chunk_id"])
                if re.search(check["query"], chunk["text"], re.IGNORECASE | re.DOTALL):
                    dotall_hits.append(chunk["chunk_id"])
            if line_hits or dotall_hits:
                chunk_id = (line_hits or dotall_hits)[0]
                text = CHUNKS[chunk_id]["text"]
                match = pattern.search(text)
                hits.append(
                    {
                        "file": name,
                        "qid": row["qid"],
                        "pattern": check["query"],
                        "recorded_hits": check.get("hits"),
                        "line_hits": line_hits,
                        "dotall_hits": dotall_hits,
                        "match": match.group(0)[:160].replace("\n", " ") if match else "",
                        "stale": bool(row.get("stale")),
                    }
                )
    return hits, errors


def main() -> int:
    errors: list[str] = []
    summaries: dict[str, dict] = {}
    for name, require_required_facts in FILES:
        file_errors, stats = check_file(name, require_required_facts)
        errors.extend(file_errors)
        summaries[name] = stats
        status = "PASS" if not file_errors else f"FAIL ({len(file_errors)})"
        print(f"{name}: {status}")
        print(
            f"  rows={stats['rows']} answerable={stats['answerable']} "
            f"not_answerable={stats['not_answerable']} gold_chunks={stats['gold_chunks']} "
            f"gold_docs={stats['gold_docs']}"
        )

    # Exact duplicate questions across the active dev, fresh, and holdout sets.
    active = {
        "dev": [row for row in load("questions.v3.jsonl") if row["split"] == "dev"],
        "fresh": load("fresh.v3.jsonl"),
        "holdout": load("holdout.v4.jsonl"),
    }
    seen: dict[str, str] = {}
    for label, rows in active.items():
        for row in rows:
            key = re.sub(r"\s+", " ", row["question"]).strip().casefold()
            if key in seen:
                errors.append(f"active duplicate question: {row['qid']} ({label}) == {seen[key]}")
            else:
                seen[key] = f"{row['qid']} ({label})"

    hits, absence_errors = absence_recheck()
    errors.extend(absence_errors)
    print(f"absence checks: {sum(1 for n in ('questions.v3.jsonl', 'fresh.v3.jsonl', 'holdout.v4.jsonl') for row in load(n) if row.get('absence_check'))} patterns, {len(hits)} hit(s)")
    for hit in hits:
        print(
            f"  {hit['file']}:{hit['qid']} recorded={hit['recorded_hits']} "
            f"line={len(hit['line_hits'])} dotall={len(hit['dotall_hits'])} "
            f"stale={hit['stale']} match={hit['match'][:100]!r}"
        )

    if errors:
        print(f"FAIL: {len(errors)} error(s)")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("PASS: corpus grounding, schema, and duplicate checks")
    if hits:
        print("NOTE: absence regex hits are reported above; inspect them for real answers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
