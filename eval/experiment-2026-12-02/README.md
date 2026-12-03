# Next Lab four-arm experiment

This directory runs the clean comparison that decides whether the LoRA adapter adds value over the base model.

## Design

- Base: `Qwen/Qwen3.5-0.8B` at revision `2fc06364715b967f1860aea9cf38778875588b17`.
- Adapters: 3 training seeds (`42`, `314`, `2026`) with checkpoints after 1, 2, and 3 epochs. Nine adapters in total.
- Arms: base closed-book, base plus RAG, adapter closed-book, adapter plus RAG.
- Questions: 70 dev and 30 clean holdout rows. Fresh is not used.
- Retrieval: fixed dense plus BM25 RRF, top 10, no cross-encoder reranker. The same sources go to every arm. This isolates generation. Production retrieval with the reranker should score higher; do not read these absolute numbers as production numbers.
- Generation: greedy, `max_new_tokens=80`, thinking disabled, BF16 on one A100.
- Primary: correct required facts and, for RAG, structurally valid citations. Unanswerable items count only for real refusals. Strict rates count failed rows as wrong.

## Commands

On Sol, from `/scratch/syadav42/nextlab-eval-2026-12-02`:

```bash
# 1. Train 3 seeds. Each run saves adapter-epoch1, adapter-epoch2, adapter-epoch3.
sbatch --account=class_cse579spring2026 --qos=class training/sol/train-array.sbatch

# 2. Prepare fixed retrieval for dev, holdout, and fresh.
sbatch --account=class_cse579spring2026 --qos=class training/sol/fast-retrieval.sbatch

# 3. Generate all arms and score them.
sbatch --account=class_cse579spring2026 --qos=class training/sol/generate.sbatch
```

The generation step writes `generation/predictions/<variant>__<split>__<arm>.jsonl` and `generation/scores/summary.{json,md}`.

## Local reproduction

The prediction records include the exact prompt messages, sources, raw output, final answer, status, token count, and elapsed time. `score_arms.py` can rescore them without a model:

```bash
python3 eval/experiment-2026-12-02/score_arms.py \
  --predictions-dir eval/experiment-2026-12-02/predictions \
  --out-dir eval/experiment-2026-12-02/scores
```

## Limits

- Retrieval has no reranker, so absolute answer scores are below production.
- Citation validity is structural only. It does not prove that a passage supports the sentence.
- The holdout is a clean candidate but has not had human review.
- Training used 97 generated rows and 12 validation rows. The result is about this adapter recipe, not about fine-tuning in general.
- The training job's final `tar` step failed because it included the tar file itself. Adapters and summaries were already saved; the generation step reads them directly.
