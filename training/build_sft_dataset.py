#!/usr/bin/env python3
"""Build a QLoRA SFT dataset from the dev prepared.json eval set.

Each example mirrors the deployed inference format exactly:
- Prompt: nextlab_rag.answering._qwen_prompt(system + 1-shot example + notes + question)
  with sources selected by eval/qwen_sweep.py select_sources (top 5, max 2 per doc).
- Completion: the gold answer with its citation label, or "NOT FOUND".

Records whose gold chunks are not among the selected sources are dropped, so the
citation label in every completion is verifiable against the prompt notes.
The test holdout (holdout-v2.jsonl / answer-eval-test-*) is never read here.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from nextlab_rag.answering import _qwen_prompt  # noqa: E402

PREPARED = REPO_ROOT / "eval/answer-eval-dev-v2m3-full/prepared.json"
OUT_DIR = REPO_ROOT / "training/data"
MAX_SOURCES = 5
MAX_PER_DOC = 2
SEED = 0


def select_sources(sources: list[dict], limit: int = 5, max_per_doc: int = 2) -> list[dict]:
    """Copied from eval/qwen_sweep.py so training matches deployment selection."""
    selected = []
    counts = {}
    for source in sources:
        doc_id = source.get("doc_id") or source.get("chunk_id", "").split("-")[0]
        if counts.get(doc_id, 0) >= max_per_doc:
            continue
        selected.append(source)
        counts[doc_id] = counts.get(doc_id, 0) + 1
        if len(selected) >= limit:
            break
    if len(selected) < limit:
        for source in sources:
            if source not in selected:
                selected.append(source)
            if len(selected) >= limit:
                break
    return selected


def completion_for(record: dict, selected: list[dict]) -> str | None:
    gold_chunks = set(record.get("gold_chunk_ids") or [])
    if not record.get("answerable"):
        return "NOT FOUND"
    # Cite every gold note present in the selection, in prompt order, so a
    # two-fact answer is never trained to cite a note that supports only part
    # of it (review round 1 finding).
    labels = [s["id"] for s in selected if s.get("chunk_id") in gold_chunks]
    if not labels:
        return None
    answer = " ".join(record["answer"].split())
    if not answer:
        return None
    if answer.endswith((".", "!", "?")):
        answer = answer[:-1].rstrip()
    if not answer:
        return None
    # Match clean_answer's deployed format: "One sentence [S2]." or "One sentence [S1][S2]."
    return f"{answer} {''.join(f'[{label}]' for label in labels)}."


def evidence_key(record: dict, qid: str) -> tuple:
    """Group id for the split: gold chunks, or a unique key per abstention."""
    if not record.get("answerable"):
        return ("NOT_FOUND", qid)
    return tuple(sorted(record.get("gold_chunk_ids") or [])) or ("NO_GOLD", qid)


def main() -> None:
    records = json.loads(PREPARED.read_text())
    examples = []
    dropped = {"gold_evidence_not_fully_selected": 0, "no_gold_label_in_notes": 0}
    for qid, rec in sorted(records.items()):
        selected = select_sources(rec.get("sources", []), MAX_SOURCES, MAX_PER_DOC)
        gold_chunks = set(rec.get("gold_chunk_ids") or [])
        if rec.get("answerable") and gold_chunks:
            selected_ids = {s.get("chunk_id") for s in selected}
            if not gold_chunks <= selected_ids:
                dropped["gold_evidence_not_fully_selected"] += 1
                continue
        completion = completion_for(rec, selected)
        if completion is None:
            dropped["no_gold_label_in_notes"] += 1
            continue
        prompt_messages = _qwen_prompt(rec["question"], selected)
        examples.append({
            "qid": qid,
            "messages": prompt_messages,
            "completion": completion,
            "evidence": evidence_key(rec, qid),
        })

    # Split by evidence group so no gold chunk appears in both train and val.
    # Force one NOT FOUND example into val so abstention is validated.
    rng = random.Random(SEED)
    groups: dict[tuple, list[dict]] = {}
    for ex in examples:
        groups.setdefault(ex["evidence"], []).append(ex)
    nf_keys = sorted(k for k in groups if k[0] == "NOT_FOUND")
    ans_keys = sorted(k for k in groups if k[0] != "NOT_FOUND")
    rng.shuffle(nf_keys)
    rng.shuffle(ans_keys)
    chosen = nf_keys[:1]
    for key in ans_keys:
        if sum(len(groups[k]) for k in chosen) >= 6:
            break
        chosen.append(key)
    val_keys = set(chosen)
    val = [dict(ex, evidence=None) for k in chosen for ex in groups[k]]
    train = [dict(ex, evidence=None) for k, exs in groups.items() if k not in val_keys for ex in exs]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("sft_train.jsonl", train), ("sft_val.jsonl", val)):
        with (OUT_DIR / name).open("w") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    val_nf = sum(1 for ex in val if ex["completion"] == "NOT FOUND")
    print(f"total={len(examples)} train={len(train)} val={len(val)} "
          f"val_not_found={val_nf} evidence_groups={len(groups)} dropped={dropped}")
    sample = train[0]
    print("--- sample prompt (messages) ---")
    for msg in sample["messages"]:
        print(f"[{msg['role']}] {msg['content'][:160]}{'...' if len(msg['content']) > 160 else ''}")
    print(f"[completion] {sample['completion']}")


if __name__ == "__main__":
    main()
