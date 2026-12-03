#!/usr/bin/env python3
"""Run the four-arm Next Lab answer experiment on a GPU.

Arms: base closed-book, base plus RAG, adapter closed-book, adapter plus RAG.
Retrieval is fixed from prepared JSON files. Every adapter is evaluated on the
same questions and the same retrieved sources.

The script resumes by (variant, arm, qid). It writes one JSONL per variant and
split under <out-dir>/predictions/.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

from answer_eval import window_text  # noqa: E402
from nextlab_rag.answering import (  # noqa: E402
    ABSTENTION_TEXT,
    _qwen_prompt,
    clean_answer,
    target_only_refusal,
    validate_citations,
)
from qwen_sweep import select_sources  # noqa: E402

MAX_NEW_TOKENS = 80
ABSTENTION = ABSTENTION_TEXT
NOT_FOUND = "NOT FOUND"
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load_prepared(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["items"] if isinstance(data, dict) and "items" in data else data
    return {str(qid): item for qid, item in items.items()}


def first_sentence(text: str) -> str:
    text = " ".join(text.split())
    match = SENTENCE_RE.search(text)
    return text[: match.start() + 1] if match else text


def closed_answer(raw: str) -> str:
    answer = first_sentence(raw.strip())
    if re.fullmatch(r"NOT FOUND[.!]?", answer, re.IGNORECASE):
        return NOT_FOUND
    return answer


def rag_sources(item: dict[str, Any], question: str, limit: int = 5) -> list[dict[str, Any]]:
    sources = [
        {**source, "chunk": None, "passage_text": window_text(source["passage_text"], question, 1200)}
        for source in select_sources(item.get("sources", []), limit)
    ]
    return sources


def generate(model, tokenizer, messages: list[dict[str, str]]) -> tuple[str, int, float, bool]:
    started = time.monotonic()
    batch = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda:0")
    with torch.inference_mode():
        tokens = model.generate(
            **batch,
            do_sample=False,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.eos_token_id,
        )
    completion = tokens[0, batch["input_ids"].shape[-1] :]
    raw = tokenizer.decode(completion, skip_special_tokens=True).strip()
    hit_cap = int(completion.shape[-1]) >= MAX_NEW_TOKENS
    return raw, int(completion.shape[-1]), time.monotonic() - started, hit_cap


def prediction_path(out_dir: Path, variant: str, split: str, arm: str) -> Path:
    return out_dir / "predictions" / f"{variant}__{split}__{arm}.jsonl"


def existing_keys(path: Path) -> set[tuple[str, str]]:
    keys = set()
    if not path.exists():
        return keys
    for row in load_jsonl(path):
        keys.add((str(row.get("arm")), str(row.get("qid"))))
    return keys


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(row, ensure_ascii=False) + "\n")
        sink.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-snapshot", required=True)
    parser.add_argument("--adapter", action="append", default=[], help="label=/path/to/adapter")
    parser.add_argument("--prepared", action="append", required=True, help="split=/path/to/prepared.json")
    parser.add_argument("--closed-config", type=Path, default=REPO / "eval/retrieval-eight-final-2026-11-25/frozen-config.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--splits", default="dev,holdout")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    wanted = {part.strip() for part in args.splits.split(",") if part.strip()}
    prepared = {}
    for spec in args.prepared:
        split, raw_path = spec.split("=", 1)
        if split in wanted:
            prepared[split] = load_prepared(Path(raw_path))
    if set(prepared) != wanted:
        raise SystemExit(f"missing prepared split(s): {wanted - set(prepared)}")

    adapters: list[tuple[str, Path]] = []
    for spec in args.adapter:
        label, raw_path = spec.split("=", 1)
        adapters.append((label, Path(raw_path)))
    variants = [("base", None)] + adapters

    config = json.loads(args.closed_config.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.base_snapshot, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.base_snapshot,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
    ).eval()

    model = base
    if adapters:
        first_label, first_path = adapters[0]
        model = PeftModel.from_pretrained(base, first_path, adapter_name=first_label)
        for label, path in adapters[1:]:
            model.load_adapter(path, adapter_name=label)
        model.eval()

    print(
        f"loaded base and {len(adapters)} adapter(s); CUDA "
        f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB",
        flush=True,
    )

    for variant, _ in variants:
        if variant != "base":
            model.set_adapter(variant)
        adapter_context = model.disable_adapter() if variant == "base" and adapters else contextlib.nullcontext()
        with adapter_context:
            for split, items in prepared.items():
                qids = list(items)
                if args.limit:
                    qids = qids[: args.limit]
                for index, qid in enumerate(qids, 1):
                    item = items[qid]
                    question = item["question"]
                    for arm in ("closed", "rag"):
                        path = prediction_path(args.out_dir, variant, split, arm)
                        done = existing_keys(path)
                        if (arm, qid) in done:
                            continue
                        status = "ok"
                        error = None
                        raw = ""
                        answer = ""
                        sources: list[dict[str, Any]] = []
                        messages: list[dict[str, str]] = []
                        citation_valid = None
                        try:
                            if arm == "closed":
                                messages = [
                                    {"role": "system", "content": config["closed_book_system"]},
                                    {
                                        "role": "user",
                                        "content": config["closed_book_user"].format(question=question),
                                    },
                                ]
                            else:
                                sources = rag_sources(item, question, 5)
                                messages = _qwen_prompt(
                                    question, sources, allow_multiple_citations=True
                                )
                            raw, tokens, elapsed, hit_cap = generate(model, tokenizer, messages)
                            if arm == "closed":
                                answer = closed_answer(raw)
                            else:
                                answer, _ = clean_answer(raw, sources)
                                if answer in {ABSTENTION, NOT_FOUND} or target_only_refusal(
                                    question, answer, sources
                                ):
                                    answer = NOT_FOUND
                                citation_valid = validate_citations(
                                    answer, (source["id"] for source in sources)
                                )["valid"]
                        except Exception as exc:  # keep the run alive and visible
                            status = "error"
                            error = f"{type(exc).__name__}: {exc}"
                            tokens = 0
                            elapsed = 0.0
                            hit_cap = False
                        row = {
                            "qid": qid,
                            "variant": variant,
                            "arm": arm,
                            "split": split,
                            "status": status,
                            "error": error,
                            "answer": answer,
                            "raw": raw,
                            "sources": [
                                {
                                    "id": source.get("id"),
                                    "chunk_id": source.get("chunk_id"),
                                    "title": source.get("title"),
                                }
                                for source in sources
                            ],
                            "messages": messages,
                            "citation_valid": citation_valid,
                            "out_tokens": tokens,
                            "elapsed_s": round(elapsed, 3),
                            "hit_token_cap": bool(hit_cap),
                        }
                        append_row(path, row)
                    if index % 10 == 0 or index == len(qids):
                        print(f"{variant} {split} {index}/{len(qids)} {qid}", flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
