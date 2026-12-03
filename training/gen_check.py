#!/usr/bin/env python3
"""Greedy generation check of a saved adapter against val examples. No training."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from train_qlora import MODEL_CANDIDATES, load_rows, sample_generation

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()

    model_id = None
    api = HfApi()
    for candidate in MODEL_CANDIDATES:
        try:
            api.model_info(candidate)
        except Exception:
            continue
        model_id = candidate
        break
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda:0")
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    val_rows = load_rows(REPO_ROOT / "training/data/gen_sft_val.jsonl")
    hits = 0
    for example in val_rows[: args.n]:
        question = example["messages"][-1]["content"].splitlines()[-1]
        gen = sample_generation(model, tokenizer, example)
        ok = gen.strip() == example["completion"].strip()
        hits += ok
        print(f"Q: {question}")
        print(f"GOLD: {example['completion']}")
        print(f"GEN : {gen}   {'MATCH' if ok else ''}")
    print(f"exact-match {hits}/{min(args.n, len(val_rows))}")


if __name__ == "__main__":
    main()
