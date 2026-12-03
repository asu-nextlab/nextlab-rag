#!/usr/bin/env python3
"""LoRA or QLoRA SFT for Qwen3.5-0.8B on the Next Lab RAG answer format.

The manual training loop uses batch size 1, gradient accumulation and
gradient checkpointing. QLoRA uses 4-bit NF4 weights and paged 8-bit AdamW;
LoRA uses BF16 weights and torch AdamW.

Loss is applied to the assistant completion only. Prompts are built by
training/build_sft_dataset.py and match nextlab_rag.answering._qwen_prompt,
the format used at inference in eval/qwen_sweep.py.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import torch
from huggingface_hub import HfApi
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "training/data"

MODEL_CANDIDATES = ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B-Instruct"]
LORA_TARGETS = [
    # Full-attention blocks (6 layers)
    "q_proj", "k_proj", "v_proj", "o_proj",
    # Linear-attention (gated delta rule) blocks (18 layers)
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
    # MLPs (all layers)
    "gate_proj", "up_proj", "down_proj",
]


def log(msg: str) -> None:
    gpu = torch.cuda.max_memory_allocated() / 2**30
    print(f"[{time.strftime('%H:%M:%S')}] {msg} | cuda_peak={gpu:.2f}GiB", flush=True)


def resolve_model_id() -> str:
    api = HfApi()
    for candidate in MODEL_CANDIDATES:
        try:
            api.model_info(candidate)
        except Exception:
            continue
        return candidate
    raise SystemExit(f"none of {MODEL_CANDIDATES} found on the Hub; pass --model")


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prompt_token_ids(tokenizer, messages: list[dict]) -> list[int]:
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if isinstance(ids, Mapping):
        ids = ids["input_ids"]
    if torch.is_tensor(ids):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise ValueError("expected one tokenized prompt")
        ids = ids[0]
    return ids


def encode_example(tokenizer, example: dict, max_len: int) -> tuple[list[int], list[int]] | None:
    """Return (input_ids, labels) with the prompt masked to -100, or None if too long."""
    prompt_ids = prompt_token_ids(tokenizer, example["messages"])
    completion_ids = tokenizer(
        example["completion"] + tokenizer.eos_token, add_special_tokens=False
    ).input_ids
    input_ids = prompt_ids + completion_ids
    if len(input_ids) > max_len:
        return None
    labels = [-100] * len(prompt_ids) + completion_ids
    return input_ids, labels


def collate(batch: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
    pad_id = collate.pad_id
    width = max(len(ids) for ids, _ in batch)
    input_ids, labels, attention = [], [], []
    for ids, lbls in batch:
        pad = width - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lbls + [-100] * pad)
        attention.append([1] * len(ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
    }


def batch_loss(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Forward pass with loss over unmasked labels only, batch size 1.

    Passes a boolean `logits_to_keep` mask so the LM head projects only the
    supervised positions instead of the full sequence (the full-vocab tensor
    over ~2k tokens is what OOM'd the 4 GB card). CE is computed in float32
    chunks over those kept positions only.
    """
    input_ids = batch["input_ids"].to(model.device)
    attention_mask = batch["attention_mask"].to(model.device)
    labels = batch["labels"].to(model.device)
    assert input_ids.shape[0] == 1, "logits_to_keep mask assumes batch size 1"
    seq_len = input_ids.shape[1]
    keep = torch.zeros(seq_len, dtype=torch.bool, device=model.device)
    # Logits at position t predict token t+1; keep positions with a supervised target.
    keep[:-1] = labels[0, 1:].ne(-100)
    if not keep.any():
        return torch.zeros((), device=model.device)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        logits_to_keep=keep,
    )
    logits = outputs.logits[0].float()
    targets = labels[0, 1:][keep[:-1]]
    total = torch.zeros((), device=model.device)
    chunk = 256
    for start in range(0, logits.shape[0], chunk):
        piece = torch.nn.functional.cross_entropy(
            logits[start : start + chunk], targets[start : start + chunk], reduction="sum"
        )
        total = total + piece
    return total / keep.sum()


@torch.no_grad()
def evaluate(model, tokenizer, rows: list[dict], max_len: int) -> tuple[float, int]:
    model.eval()
    losses = []
    skipped = 0
    for example in rows:
        encoded = encode_example(tokenizer, example, max_len)
        if encoded is None:
            skipped += 1
            continue
        batch = collate([(encoded)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = batch_loss(model, batch)
        losses.append(loss.item())
    model.train()
    avg = sum(losses) / len(losses) if losses else float("nan")
    return avg, skipped


@torch.no_grad()
def sample_generation(model, tokenizer, example: dict) -> str:
    was_training = model.training
    model.eval()
    prompt_ids = prompt_token_ids(tokenizer, example["messages"])
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    out = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=48,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    if was_training:
        model.train()
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("qlora", "lora"), default="qlora")
    parser.add_argument("--model", help="Hugging Face model ID or local snapshot path")
    parser.add_argument("--train-file", type=Path, default=DATA_DIR / "gen_sft_train.jsonl")
    parser.add_argument("--val-file", type=Path, default=DATA_DIR / "gen_sft_val.jsonl")
    parser.add_argument("--run-dir", type=Path, default=REPO_ROOT / "training/runs/run-0001")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=3072)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-generation-check", action="store_true")
    args = parser.parse_args()

    # Refuse to train on data that leaks an eval question or gold chunk. The
    # checker writes training/data/leakage-report.json and has no skip flag.
    check_cmd = [
        sys.executable,
        str(REPO_ROOT / "training/check_training_leakage.py"),
        "--train-file",
        str(args.train_file),
        "--train-file",
        str(args.val_file),
    ]
    print(f"[leakage] checking {args.train_file} and {args.val_file}", flush=True)
    check = subprocess.run(check_cmd)
    if check.returncode != 0:
        raise SystemExit(
            "training leakage check failed; see training/data/leakage-report.json"
        )

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    (args.run_dir).mkdir(parents=True, exist_ok=True)

    model_id = args.model or resolve_model_id()
    log(f"model={model_id} method={args.method}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    collate.pad_id = tokenizer.pad_token_id

    train_rows = load_rows(args.train_file)
    val_rows = load_rows(args.val_file)
    train_encoded = [e for e in (encode_example(tokenizer, r, args.max_len) for r in train_rows) if e]
    dropped = len(train_rows) - len(train_encoded)
    val_encoded = [e for e in (encode_example(tokenizer, r, args.max_len) for r in val_rows) if e]
    if not train_encoded:
        raise SystemExit("no training examples fit within --max-len")
    lengths = sorted(len(ids) for ids, _ in train_encoded)
    log(f"train={len(train_encoded)} (dropped_too_long={dropped}) val={len(val_rows)} "
        f"val_encoded={len(val_encoded)} "
        f"tokens: min={lengths[0]} median={lengths[len(lengths)//2]} max={lengths[-1]}")

    model_kwargs = {"dtype": torch.bfloat16, "low_cpu_mem_usage": True}
    if args.method == "qlora":
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs).to("cuda:0")
    model.config.use_cache = False
    if args.method == "qlora":
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
            bias="none", task_type="CAUSAL_LM", target_modules=LORA_TARGETS,
        ),
    )
    model.print_trainable_parameters()
    model.train()

    if args.method == "qlora":
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.lr)
    else:
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    steps_per_epoch = math.ceil(len(train_encoded) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = transformers_get_schedule(total_steps, optimizer)
    log(f"steps_per_epoch={steps_per_epoch} total_steps={total_steps}")

    order = list(range(len(train_encoded)))
    step = 0
    for epoch in range(args.epochs):
        random.shuffle(order)
        running = 0.0
        micro = 0
        for i in order:
            batch = collate([train_encoded[i]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = batch_loss(model, batch)
            (loss / args.grad_accum).backward()
            running += loss.item()
            micro += 1
            if micro == args.grad_accum:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                log(f"epoch={epoch + 1} step={step}/{total_steps} "
                    f"loss={running / micro:.4f} lr={scheduler.get_last_lr()[0]:.2e}")
                running, micro = 0.0, 0.0
        if micro:  # flush the epoch tail so no gradient crosses an epoch boundary
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            log(f"epoch={epoch + 1} step={step}/{total_steps} "
                f"loss={running / micro:.4f} (tail {micro} microbatches) "
                f"lr={scheduler.get_last_lr()[0]:.2e}")
        val_loss, val_skipped = evaluate(model, tokenizer, val_rows, args.max_len)
        log(f"epoch={epoch + 1} done val_loss={val_loss:.4f} val_skipped_too_long={val_skipped}")
        adapter_dir = args.run_dir / f"adapter-epoch{epoch + 1}"
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        log(f"saved adapter to {adapter_dir}")

    if not args.skip_generation_check:
        for example in val_rows[:2]:
            print(f"Q: {example['messages'][-1]['content'].splitlines()[-1]}")
            print(f"GOLD: {example['completion']}")
            print(f"GEN : {sample_generation(model, tokenizer, example)}")

    with (args.run_dir / "run-summary.json").open("w") as fh:
        json.dump({
            "model_id": model_id, "method": args.method,
            "train_file": str(args.train_file), "val_file": str(args.val_file),
            "epochs": args.epochs, "lr": args.lr,
            "grad_accum": args.grad_accum, "lora_r": args.lora_r,
            "train_examples": len(train_encoded), "val_examples": len(val_rows),
            "dropped_too_long": dropped, "total_steps": total_steps,
            "cuda_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        }, fh, indent=2)
    log("done")


def transformers_get_schedule(total_steps: int, optimizer) -> object:
    from transformers import get_cosine_schedule_with_warmup

    return get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=3, num_training_steps=total_steps)


if __name__ == "__main__":
    main()
