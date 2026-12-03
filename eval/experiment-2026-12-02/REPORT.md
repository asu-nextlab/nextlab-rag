# Four-arm fine-tuning experiment

Run date: 2026-12-02. This is the experiment that decides whether the LoRA adapter adds a reliable gain over the base model, and whether a different fine-tuning framework is worth adopting.

## Design

- Base model: `Qwen/Qwen3.5-0.8B`, revision `2fc06364715b967f1860aea9cf38778875588b17`.
- Adapters: seeds `42`, `314`, and `2026`, with checkpoints after 1, 2, and 3 epochs. Nine adapters.
- Arms: base closed-book, base plus RAG, adapter closed-book, adapter plus RAG.
- Questions: 70 dev and 30 clean holdout rows. The 30 comparison-only test rows and the 24 fresh rows are not used.
- Retrieval: fixed dense plus BM25 RRF, top 10, no cross-encoder reranker. Every arm sees the same retrieved sources. This isolates generation. Production retrieval with the reranker should score higher.
- Generation: greedy, 80 new tokens, thinking disabled, BF16 on one A100.
- Primary: correct required facts and, for RAG, a structurally valid citation. Unanswerable items count only for real refusals. Strict rates count failed rows as wrong.

## Headline

| Comparison | Base | Adapter mean | Delta | Paired 95% CI |
| --- | ---: | ---: | ---: | --- |
| Dev, RAG | 38/70 (54.3%) | 42.1/70 (60.2%) | +0.059 | [-0.025, +0.144] |
| Holdout, RAG | 20/30 (66.7%) | 22.3/30 (74.4%) | +0.078 | [-0.074, +0.237] |
| Dev, closed-book | 3/70 (4.3%) | 8.1/70 (11.6%) | +0.073 | [+0.017, +0.137] |
| Holdout, closed-book | 1/30 (3.3%) | 2.1/30 (7.0%) | +0.037 | [-0.015, +0.107] |

The direction is positive in all four comparisons. All nine adapters beat the base on dev RAG; seven beat it on holdout RAG and two matched it. The adapters share the same base model and questions, so that is not nine independent trials. No individual adapter or the adapter mean clears the pre-specified bar of a 95% paired interval above zero on both dev and holdout RAG.

## Per-adapter RAG results

| Adapter | Dev | Holdout | Dev delta | Holdout delta |
| --- | ---: | ---: | ---: | ---: |
| seed42-e1 | 41/70 | 25/30 | +3 | +5 |
| seed42-e2 | 41/70 | 22/30 | +3 | +2 |
| seed42-e3 | 40/70 | 22/30 | +2 | +2 |
| seed314-e1 | 41/70 | 24/30 | +3 | +4 |
| seed314-e2 | 43/70 | 23/30 | +5 | +3 |
| seed314-e3 | 44/70 | 23/30 | +6 | +3 |
| seed2026-e1 | 43/70 | 22/30 | +5 | +2 |
| seed2026-e2 | 43/70 | 20/30 | +5 | 0 |
| seed2026-e3 | 43/70 | 20/30 | +5 | 0 |

Best dev adapter: seed314-e3 at 62.9%. Best holdout adapter: seed42-e1 at 83.3%. They are not the same adapter. Dev adapter counts range from 40 to 44, holdout counts from 20 to 25. The spread across seeds and epochs is about the same size as the mean gain.

## Where the gain comes from

Dev answerable correct rises from 30/59 for base RAG to a mean of 35.0/59 for the adapters. Holdout answerable correct rises from 18/27 to a mean of 19.9/27. The adapter loses a little on dev unanswerable refusals, 8/11 to 7.1/11, and gains a little on holdout refusals, 2/3 to 2.4/3. The main change is more correct answerable answers, not better abstention.

By type, the largest dev gain is single-hop, about +2.4 questions, with smaller gains in social, timeline, and transcript. Holdout multi-hop gains about +2.2 questions while timeline loses about -1.1. These are small counts on a 30-question holdout.

Closed-book adapters mostly learn to refuse. Answerable closed-book accuracy stays at 0 to 2 of 59 on dev and 0 of 27 on holdout. The closed-book gain is a refusal-behavior gain, not knowledge.

## Decision

Do not promote a specific adapter or switch fine-tuning frameworks on this evidence. The adapter direction is consistently positive on dev, but the effect is small, the holdout interval includes zero, and the seed and epoch spread is larger than the mean gain. The current Transformers plus PEFT loop is adequate for this model and data size. The bottleneck is the training set size and the evaluation resolution, not the training framework.

If the work continues, the useful next steps are:

1. Add more independent training rows and a larger human-reviewed holdout before another adapter comparison.
2. Keep the current stack. A TRL `SFTTrainer` port is optional for resume and mid-training evaluation, not a quality fix.
3. Use the adapter only as a small behavior improvement, if at all, and report the uncertainty. Do not claim a general fine-tuning win.

## Build-eval baseline

The formal V3 build-eval baseline used the 70 dev questions and the base plus RAG arm:

- Strict correct: 38/70 (54.3%).
- Answerable: 30/59 (50.8%).
- Unanswerable refusals: 8/11 (72.7%).
- Citation labels structurally valid: 54/54 (100%).
- Report: `.claude/hillclimb/nextlab-rag/report.html`.

## Artifacts

- Predictions: `eval/experiment-2026-12-02/results/predictions/`
- Scores: `eval/experiment-2026-12-02/results/scores/summary.md`
- Build-eval: `eval/build-eval-v3/`
- Run commands and limits: `eval/experiment-2026-12-02/README.md`

Citation validity is structural only. It does not prove that a passage supports the sentence. The holdout is a clean candidate but has not had human review. The retrieval reranker is disabled for this experiment; production numbers should be higher.

## Run provenance

- Sol account: `class_cse579spring2026`, QoS `class`, partition `public`, one A100 per job.
- Training array: job `3021604`, seeds `42`, `314`, `2026`, 3 epochs each. The array tasks exited nonzero only because the final `tar` step included the tar file itself; all nine adapters and run summaries were saved before that step.
- Fast retrieval: job `3022460`, dense plus BM25 RRF, no reranker, 10 sources per question.
- Generation and scoring: job `3022996`, completed 2026-12-02.
- Build-eval baseline: 70 dev questions, base plus RAG, strict 38/70.

## Full checkpoint table and single-model view

The headline table uses the mean of nine independently trained checkpoints because training is stochastic. The full per-checkpoint table is in [full_table.md](results/full_table.md). It lists every seed and epoch for all four arms, not just the average.

The best dev-selected checkpoint is `seed314-e3`. If one model must be chosen without looking at the holdout, its result is:

| Arm | Dev | Holdout |
| --- | ---: | ---: |
| Base, no RAG | 3/70 | 1/30 |
| Base plus RAG | 38/70 | 20/30 |
| seed314-e3, no RAG | 12/70 | 3/30 |
| seed314-e3 plus RAG | 44/70 | 23/30 |

This is a cleaner four-arm view for one model. It still does not clear the bar for promotion because the holdout gain is three questions and the holdout has only 30 questions. The average remains the better summary of the recipe, and the full table is the better audit of what happened.
