#!/usr/bin/env python3
"""Mechanical checks for draft training questions.

Checks one draft file for: schema, qid prefix, question_type validity,
quote support (verbatim whitespace-normalized substring of the chunk),
gold chunks inside the agent's assigned slice, gold chunks NOT in the
holdout-v2 or retired-test gold sets, near-duplicate questions against
dev/holdout/retired and other draft files, and answerable/unanswerable
field consistency. Exit code 1 if any problem is found.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REQUIRED = [
    "qid", "question", "question_type", "answer", "answer_aliases",
    "gold_chunk_ids", "gold_doc_ids", "support_quotes", "source_type",
    "difficulty", "answerable", "absence_check", "notes",
]
TYPES = {"single_hop", "multi_hop", "transcript", "social", "timeline",
         "conflict", "unanswerable", "incomplete_capture"}
NOT_FOUND_ANSWER = "the corpus does not establish this."


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def words(text: str) -> frozenset:
    return frozenset(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().split("\n"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--slice-start", type=int, required=True, help="1-based first chunk line")
    parser.add_argument("--slice-end", type=int, required=True, help="1-based last chunk line")
    parser.add_argument("--qid-prefix", required=True)
    args = parser.parse_args()

    chunks: dict[str, dict] = {}
    for i, line in enumerate((REPO / "dataset/chunks.jsonl").read_text().split("\n"), 1):
        if line.strip():
            record = json.loads(line)
            record["_line"] = i
            chunks[record["chunk_id"]] = record

    forbidden_chunks: set[str] = set()
    existing_questions: list[tuple[str, frozenset]] = []
    for rel in ["eval/holdout-v2.jsonl", "eval/retired-test-v1.jsonl", "eval/questions.jsonl"]:
        for record in load_jsonl(REPO / rel):
            forbidden_chunks.update(record.get("gold_chunk_ids") or [])
            existing_questions.append((rel, words(record["question"])))

    problems: list[str] = []
    drafts = load_jsonl(args.file)
    seen_local: list[tuple[str, frozenset]] = []
    counts: dict[str, int] = {}

    for n, rec in enumerate(drafts, 1):
        where = f"{args.file.name}:{n}"
        for field in REQUIRED:
            if field not in rec:
                problems.append(f"{where}: missing field {field}")
        if rec.get("qid", "").startswith("q0") or rec.get("qid", "").startswith("h0"):
            problems.append(f"{where}: qid {rec.get('qid')} collides with existing eval id scheme")
        if not rec.get("qid", "").startswith(args.qid_prefix):
            problems.append(f"{where}: qid {rec.get('qid')} lacks prefix {args.qid_prefix}")
        qtype = rec.get("question_type")
        if qtype not in TYPES:
            problems.append(f"{where}: bad question_type {qtype!r}")
        counts[qtype] = counts.get(qtype, 0) + 1

        gold = rec.get("gold_chunk_ids") or []
        answerable = rec.get("answerable")
        if answerable and not gold:
            problems.append(f"{where}: answerable but no gold_chunk_ids")
        if answerable:
            quotes = {q.get("chunk_id"): norm(q.get("quote", "")) for q in rec.get("support_quotes") or []}
            answer_words = words(rec.get("answer", ""))
            for chunk_id in gold:
                chunk = chunks.get(chunk_id)
                if chunk is None:
                    problems.append(f"{where}: gold chunk {chunk_id} not in chunks.jsonl")
                    continue
                if not chunk["_line"] or not (args.slice_start <= chunk["_line"] <= args.slice_end):
                    problems.append(
                        f"{where}: chunk {chunk_id} is line {chunk['_line']}, "
                        f"outside slice {args.slice_start}-{args.slice_end}")
                if chunk_id in forbidden_chunks:
                    problems.append(f"{where}: chunk {chunk_id} is holdout/retired gold — FORBIDDEN")
                quote = quotes.get(chunk_id)
                if not quote:
                    problems.append(f"{where}: no support_quote for chunk {chunk_id}")
                elif quote not in norm(chunk["text"]):
                    problems.append(f"{where}: quote for {chunk_id} not found verbatim in chunk text")
                cited_doc = chunk.get("doc_id")
                if cited_doc and cited_doc not in (rec.get("gold_doc_ids") or []):
                    problems.append(f"{where}: gold_doc_ids missing {cited_doc} for chunk {chunk_id}")
            if not (answer_words & words(" ".join(norm(q) for q in quotes.values() or [""]))):
                pass  # word overlap is informational; exact support is checked above
        else:
            if gold:
                problems.append(f"{where}: unanswerable but has gold_chunk_ids")
            if norm(rec.get("answer", "")) != NOT_FOUND_ANSWER:
                problems.append(f"{where}: unanswerable answer must be exactly 'The corpus does not establish this.'")
            if not rec.get("absence_check"):
                problems.append(f"{where}: unanswerable needs absence_check with the search query")

        qwords = words(rec.get("question", ""))
        for rel, ref in existing_questions:
            if jaccard(qwords, ref) > 0.6:
                problems.append(f"{where}: question too close to {rel} question (Jaccard > 0.6): {rec.get('question', '')[:80]}")
                break
        for other_qid, ref in seen_local:
            if jaccard(qwords, ref) > 0.6:
                problems.append(f"{where}: near-duplicate of {other_qid}")
                break
        seen_local.append((rec.get("qid", f"line{n}"), qwords))

    # Cross-agent near-duplicate check against other draft files present.
    for other in (args.file.parent).glob("drafts-*.jsonl"):
        if other == args.file:
            continue
        try:
            others = load_jsonl(other)
        except Exception:
            continue
        for n, rec in enumerate(drafts, 1):
            qwords = words(rec.get("question", ""))
            for other_rec in others:
                if jaccard(qwords, words(other_rec.get("question", ""))) > 0.6:
                    problems.append(
                        f"{args.file.name}:{n}: near-duplicate of {other.name}:{other_rec.get('qid')}")
                    break

    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"{args.file.name}: {len(drafts)} drafts ({summary})")
    if problems:
        print(f"PROBLEMS ({len(problems)}):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("OK: zero problems")
    return 0


if __name__ == "__main__":
    sys.exit(main())
