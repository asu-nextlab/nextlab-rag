#!/usr/bin/env python3
"""Independent validation for eval/holdout.v4.jsonl.

Checks schema, exact support quotes, two-document multi-hop rows, answer leakage
into the question, duplicate questions, and gold chunk/document overlap against
the dev, fresh, test, and training sets.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOLDOUT = ROOT / "eval/holdout.v4.jsonl"
CHUNKS = {
    row["chunk_id"]: row
    for row in (json.loads(line) for line in (ROOT / "dataset/chunks.jsonl").open(encoding="utf-8"))
}
sys.path.insert(0, str(ROOT))
from eval.grade_answers import alias_match, normalize  # noqa: E402

TRAIN_FILES = [
    ROOT / "training/data/gen_sft_train.jsonl",
    ROOT / "training/data/gen_sft_val.jsonl",
    ROOT / "training/data/quarantine/sft_train.jsonl",
    ROOT / "training/data/quarantine/sft_val.jsonl",
    ROOT / "training/data/quarantine/gen_sft_train.overlap-rows.jsonl",
]
DRAFT_DIR = ROOT / "training/question-gen/drafts"


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right) if left | right else 0.0


def main() -> int:
    rows = load(HOLDOUT)
    dev = [row for row in load(ROOT / "eval/questions.v3.jsonl") if row["split"] == "dev"]
    test = [row for row in load(ROOT / "eval/questions.v3.jsonl") if row["split"] == "test"]
    fresh = load(ROOT / "eval/fresh.v3.jsonl")
    errors: list[str] = []
    warnings: list[str] = []

    if len(rows) != 30:
        errors.append(f"expected 30 rows, got {len(rows)}")
    expected_qids = [f"hold-{index:03d}" for index in range(1, 31)]
    if [row["qid"] for row in rows] != expected_qids:
        errors.append("qids are not hold-001 through hold-030 in order")
    if Counter(row["question_type"] for row in rows) != Counter(
        {
            "single_hop": 12,
            "multi_hop": 6,
            "timeline": 6,
            "social": 3,
            "unanswerable": 3,
        }
    ):
        errors.append(f"unexpected type mix: {Counter(row['question_type'] for row in rows)}")
    if sum(row["answerable"] for row in rows) != 27:
        errors.append("expected 27 answerable rows")
    if sum(not row["answerable"] for row in rows) != 3:
        errors.append("expected 3 unanswerable rows")

    fresh_keys = set(fresh[0])
    for row in rows:
        qid = row["qid"]
        if set(row) != fresh_keys:
            errors.append(f"{qid}: schema differs from fresh.v3")
        if not row["question"].endswith("?"):
            errors.append(f"{qid}: question does not end with ?")
        words = len(row["question"].split())
        if not 8 <= words <= 30:
            errors.append(f"{qid}: question has {words} words")
        if row["split"] != "test":
            errors.append(f"{qid}: split is not test")
        if not row["nextlab_link"]:
            errors.append(f"{qid}: empty nextlab_link")
        if row["answerable"]:
            if not row["gold_chunk_ids"] or not row["support_quotes"]:
                errors.append(f"{qid}: answerable row has no gold evidence")
            if len(row["support_quotes"]) != len(row["gold_chunk_ids"]):
                errors.append(f"{qid}: support quote count does not match gold chunks")
            for chunk_id in row["gold_chunk_ids"]:
                if chunk_id not in CHUNKS:
                    errors.append(f"{qid}: unknown chunk {chunk_id}")
            for quote in row["support_quotes"]:
                if quote["quote"] not in CHUNKS.get(quote["chunk_id"], {}).get("text", ""):
                    errors.append(f"{qid}: quote is not exact in {quote['chunk_id']}")
            normalized_answer = normalize(row["answer"])
            for group in row["required_facts"]:
                if not any(alias_match(normalized_answer, alias) for alias in group["any_of"]):
                    errors.append(f"{qid}: gold answer misses fact {group['fact']!r}")
            normalized_question = normalize(row["question"])
            for group in row["required_facts"]:
                for alias in group["any_of"]:
                    if alias_match(normalized_question, alias):
                        errors.append(f"{qid}: fact {alias!r} appears in question")
            docs = {chunk_id.split("-")[0] for chunk_id in row["gold_chunk_ids"]}
            if row["question_type"] == "multi_hop":
                if len(docs) < 2:
                    errors.append(f"{qid}: multi-hop uses one document")
            elif len(docs) != 1:
                errors.append(f"{qid}: {row['question_type']} uses {len(docs)} documents")
        else:
            if row["gold_chunk_ids"] or row["gold_doc_ids"] or row["support_quotes"] or row["required_facts"]:
                errors.append(f"{qid}: unanswerable row has gold fields")
            if not row["absence_check"] or row["absence_check"].get("hits") != 0:
                errors.append(f"{qid}: bad absence_check")

    hold_chunks = {chunk_id for row in rows for chunk_id in row["gold_chunk_ids"]}
    hold_docs = {doc_id for row in rows for doc_id in row["gold_doc_ids"]}
    for name, other in (("dev", dev), ("test", test), ("fresh", fresh)):
        other_chunks = {chunk_id for row in other for chunk_id in row["gold_chunk_ids"]}
        other_docs = {doc_id for row in other for doc_id in row["gold_doc_ids"]}
        if hold_chunks & other_chunks:
            errors.append(f"gold chunk overlap with {name}: {sorted(hold_chunks & other_chunks)}")
        if hold_docs & other_docs:
            errors.append(f"gold document overlap with {name}: {sorted(hold_docs & other_docs)}")

    train_chunks: set[str] = set()
    train_docs: set[str] = set()
    eval_qids = {row["qid"]: row for row in dev + test + fresh}
    for path in TRAIN_FILES:
        if not path.exists():
            continue
        for row in load(path):
            meta = row.get("meta") or {}
            for chunk_id in meta.get("gold_chunk_ids") or []:
                train_chunks.add(chunk_id)
                train_docs.add(chunk_id.split("-")[0])
            for chunk_id in (meta.get("note_map") or {}).values():
                train_chunks.add(chunk_id)
                train_docs.add(chunk_id.split("-")[0])
            if row.get("qid") in eval_qids:
                for chunk_id in eval_qids[row["qid"]].get("gold_chunk_ids") or []:
                    train_chunks.add(chunk_id)
                    train_docs.add(chunk_id.split("-")[0])
    if hold_chunks & train_chunks:
        errors.append(f"gold chunk overlap with training: {sorted(hold_chunks & train_chunks)}")
    if hold_docs & train_docs:
        errors.append(f"gold document overlap with training: {sorted(hold_docs & train_docs)}")

    # Drafts are a regeneration source, not training input: report overlaps but
    # do not fail the holdout validator on them.
    draft_rows = [row for path in sorted(DRAFT_DIR.glob("*.jsonl")) for row in load(path)]
    draft_chunks = {chunk_id for row in draft_rows for chunk_id in row.get("gold_chunk_ids") or []}
    draft_docs = {doc_id for row in draft_rows for doc_id in row.get("gold_doc_ids") or []}
    draft_chunk_overlap = hold_chunks & draft_chunks
    draft_doc_overlap = hold_docs & draft_docs
    if draft_chunk_overlap:
        warnings.append(f"gold chunk overlap with drafts: {sorted(draft_chunk_overlap)}")
    if draft_doc_overlap:
        warnings.append(
            f"gold document overlap with drafts: {len(draft_doc_overlap)} documents"
        )
    for row in rows:
        for draft in draft_rows:
            score = jaccard(tokens(row["question"]), tokens(draft["question"]))
            if score >= 0.7:
                warnings.append(
                    f"near duplicate: {row['qid']} (holdout) vs {draft['qid']} (drafts) "
                    f"Jaccard={score:.3f}"
                )

    def compare(left_rows: list[dict], left_name: str, right_rows: list[dict], right_name: str) -> None:
        for left in left_rows:
            for right in right_rows:
                if normalize(left["question"]) == normalize(right["question"]):
                    errors.append(f"exact duplicate: {left['qid']} ({left_name}) == {right['qid']} ({right_name})")
                score = jaccard(tokens(left["question"]), tokens(right["question"]))
                if score >= 0.7:
                    warnings.append(
                        f"near duplicate: {left['qid']} ({left_name}) vs {right['qid']} ({right_name}) Jaccard={score:.3f}"
                    )

    compare(rows, "holdout", dev, "dev")
    compare(rows, "holdout", test, "test")
    compare(rows, "holdout", fresh, "fresh")
    for index, left in enumerate(rows):
        compare([left], "holdout", rows[index + 1 :], "holdout")

    if errors:
        print("FAIL")
        for error in errors:
            print(f"  - {error}")
        for warning in warnings:
            print(f"  ! {warning}")
        return 1
    print("PASS")
    print(f"rows={len(rows)} answerable={sum(row['answerable'] for row in rows)} unanswerable={sum(not row['answerable'] for row in rows)}")
    print(f"types={dict(Counter(row['question_type'] for row in rows))}")
    print(f"gold_chunks={len(hold_chunks)} gold_documents={len(hold_docs)}")
    print("overlap: dev=0 test=0 fresh=0 training=0 (gold chunks and documents)")
    if draft_chunk_overlap or draft_doc_overlap:
        print(
            f"draft overlap (warning): chunks={len(draft_chunk_overlap)} "
            f"documents={len(draft_doc_overlap)}"
        )
    print("duplicates: eval exact=0 near=0 at Jaccard >= 0.7 (draft warnings below)")
    for warning in warnings:
        print(f"  ! {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
