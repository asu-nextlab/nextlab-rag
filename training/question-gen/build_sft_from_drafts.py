#!/usr/bin/env python3
"""Build SFT training data from the reviewed question-gen drafts.

Builds Qwen prompts with shuffled evidence and distractors. Each completion
cites the supporting notes or says "NOT FOUND". Evaluation evidence is
excluded from all notes.

Outputs:
  training/data/gen_sft_train.jsonl / gen_sft_val.jsonl  (split by evidence group)
  training/question-gen/digest.md  (human-review digest of every draft)

Excluded qids (human strikes) go in training/question-gen/excluded.txt, one per line.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from nextlab_rag.answering import _qwen_prompt  # noqa: E402

DRAFTS_DIR = REPO / "training/question-gen/drafts"
OUT_DIR = REPO / "training/data"
DIGEST = REPO / "training/question-gen/digest.md"
EXCLUDE = REPO / "training/question-gen/excluded.txt"
CORPUS = REPO / "dataset/chunks.jsonl"
NOTES_TOTAL = 5
SEED = 0


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


def split_drafts(drafts: list[dict], rng: random.Random) -> tuple[list[dict], list[dict]]:
    pending = {draft["qid"]: draft for draft in drafts}
    by_chunk = defaultdict(list)
    for draft in drafts:
        for chunk_id in draft["gold_chunk_ids"]:
            by_chunk[chunk_id].append(draft["qid"])
    answerable = []
    unanswerable = []
    for draft in drafts:
        qid = draft["qid"]
        if qid not in pending:
            continue
        group = [pending.pop(qid)]
        if not draft["answerable"]:
            unanswerable.append(group)
            continue
        # Include every draft connected by shared evidence, even indirectly.
        for member in group:
            for chunk_id in member["gold_chunk_ids"]:
                for related_qid in by_chunk.pop(chunk_id, []):
                    if related_qid in pending:
                        group.append(pending.pop(related_qid))
        answerable.append(group)

    rng.shuffle(unanswerable)
    rng.shuffle(answerable)
    val = [row for group in unanswerable[:3] for row in group]
    target = max(3, round(len(drafts) * 0.1))
    for group in answerable:
        if len(val) >= target:
            break
        val.extend(group)
    val_ids = {draft["qid"] for draft in val}
    return [draft for draft in drafts if draft["qid"] not in val_ids], val


def main() -> None:
    chunks = {row["chunk_id"]: row for row in load_jsonl(CORPUS)}
    excluded = set(EXCLUDE.read_text().split()) if EXCLUDE.exists() else set()
    drafts = [row for letter in "ABCD" for row in load_jsonl(DRAFTS_DIR / f"drafts-{letter}.jsonl")]
    kept = [row for row in drafts if row["qid"] not in excluded]
    skipped = [row["qid"] for row in drafts if row["qid"] in excluded]
    eval_gold = {
        chunk_id
        for name in ("questions.jsonl", "holdout-v2.jsonl", "retired-test-v1.jsonl")
        for row in load_jsonl(REPO / "eval" / name)
        for chunk_id in row["gold_chunk_ids"]
    }
    draft_gold = {chunk_id for row in kept for chunk_id in row["gold_chunk_ids"]}
    if draft_gold & eval_gold:
        raise ValueError("A training draft cites protected evaluation evidence.")
    distractor_ids = sorted(chunks.keys() - eval_gold - draft_gold)

    rng = random.Random(SEED)
    train_drafts, val_drafts = split_drafts(kept, rng)
    examples = []
    for rec in train_drafts + val_drafts:
        qid = rec["qid"]
        gold_ids = rec["gold_chunk_ids"]
        note_ids = gold_ids + rng.sample(distractor_ids, NOTES_TOTAL - len(gold_ids))
        rng.shuffle(note_ids)
        sources = []
        for pos, chunk_id in enumerate(note_ids, 1):
            sources.append({
                "id": f"S{pos}",
                "chunk_id": chunk_id,
                "doc_id": chunks[chunk_id]["doc_id"],
                "passage_text": chunks[chunk_id]["text"],
            })
        if rec["answerable"]:
            labels = "".join(f"[{s['id']}]" for s in sources if s["chunk_id"] in gold_ids)
            answer = " ".join(rec["answer"].split()).rstrip(".!?")
            completion = f"{answer} {labels}."
        else:
            completion = "NOT FOUND"
        examples.append({
            "qid": qid,
            "question_type": rec["question_type"],
            "messages": _qwen_prompt(rec["question"], sources, allow_multiple_citations=True),
            "completion": completion,
            "meta": {
                "gold_chunk_ids": gold_ids,
                "note_map": {s["id"]: s["chunk_id"] for s in sources},
                "source_file": f"drafts-{qid[1]}",
            },
        })
    train = examples[:len(train_drafts)]
    val = examples[len(train_drafts):]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("gen_sft_train.jsonl", train), ("gen_sft_val.jsonl", val)):
        with (OUT_DIR / name).open("w") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Digest for human review: question, target, gold chunks, verbatim quote spot.
    with DIGEST.open("w") as fh:
        fh.write("# Generated training questions - human review digest\n\n")
        fh.write(f"{len(examples)} examples from the reviewed drafts "
                 f"({len(train)} train / {len(val)} val held out by evidence group). ")
        fh.write(f"Excluded qids: {sorted(excluded) or 'none'}.\n\n")
        fh.write("To strike a question, add its qid to training/question-gen/excluded.txt "
                 "and rerun build_sft_from_drafts.py.\n\n")
        for letter in "ABCD":
            fh.write(f"## drafts-{letter}\n\n")
            for ex in [e for e in examples if e["qid"].startswith(f"g{letter}-")]:
                nm = ex["meta"]["note_map"]
                gold_notes = [nid for nid, cid in nm.items() if cid in ex["meta"]["gold_chunk_ids"]]
                fh.write(f"### {ex['qid']} [{ex['question_type']}] notes={','.join(gold_notes) or '-'}\n")
                fh.write(f"Q: {ex['messages'][-1]['content'].rsplit('Question: ', 1)[-1].split(chr(10))[0]}\n")
                fh.write(f"A: {ex['completion']}\n")
                for nid, cid in nm.items():
                    if nid in gold_notes:
                        fh.write(f"- {nid} = {cid}\n")
                fh.write("\n")

    print(f"examples={len(examples)} train={len(train)} val={len(val)} excluded={len(skipped)}")
    print("types:", dict(Counter(e["question_type"] for e in examples)))
    print(f"multi-label completions: {sum(1 for e in examples if e['completion'].count('[S') >= 2)}")
    print(f"digest: {DIGEST}")


if __name__ == "__main__":
    main()
