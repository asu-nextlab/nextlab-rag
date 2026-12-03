# Training question generation — orchestration state

Goal: ~200 draft SFT questions (160 answerable, 40 unanswerable) from the
corpus, machine-verified, then reviewed and revised under Sol guidance, then
human-reviewed. Output feeds `training/build_sft_dataset.py` (or its successor).

Pipeline: generate (4 ASU agents, corpus slices) -> verify_drafts.py ->
Sol 6.2 review round(s) -> revise -> final verifier pass -> human review.

## Rules locked in

- Generators never open eval/holdout-v2.jsonl, eval/retired-test-v1.jsonl,
  eval/answer-eval-test-*/, eval/closed-book-qwen-* (contamination).
- Verifier rejects holdout/retired gold chunks and near-duplicates of any
  existing eval question (word Jaccard > 0.6).
- All gold chunks must come from the agent's assigned slice.

## Slices (dataset/chunks.jsonl, 4407 lines)

| agent | model (pi, thinking=high) | lines | output |
|---|---|---|---|
| A | asu/glm-5-3 | 1-1100 | drafts/drafts-A.jsonl |
| B | asu/muse-spark-open | 1101-2200 | drafts/drafts-B.jsonl |
| C | asu/mimo-v2-6-pro | 2201-3300 | drafts/drafts-C.jsonl |
| D | asu/deepseek-v4-1-flash | 3301-4407 | drafts/drafts-D.jsonl |

## Status log

- 2026-11-24: brief + verifier written; verifier self-test passed (4 planted
  defects all caught). Generators spawned (async). Next: Sol review when all
  four report done.
- 2026-11-24: agent B done — 50 drafts, verifier clean (30 single_hop, 7
  multi_hop, 5 timeline, 3 social, 5 unanswerable). Agent flagged for review
  round: gB-042 weak date signal, gB-032 same-doc multi-hop, gB-028/033
  overlapping EDge AI content. A, C, D still running.
- 2026-11-24: agent D's file landed: 50 drafts, verifier clean (same mix as B).
  Agent C stalled twice without writing a file (asked a verifier-internals
  question, then ended a run with no result). C's slice reassigned to a fresh
  agent (C2, deepseek-v4-1-flash) writing drafts-C.jsonl. A still running.
  Verified locally: B and D both "OK: zero problems" (including cross-file
  duplicate check against each other).
- 2026-11-24: agent D final report received (file already verified clean).
  Notable for review round: slice 3301-4407 is entirely ASR transcripts, so no
  conflict/incomplete_capture types were possible; ~10 drafts quote garbled
  ASR text verbatim (answers normalize, quotes don't); 30 of 50 questions
  ground in one doc (cb1ffb84eebf241ca7fa) — concentration to balance in
  review. Unanswerables avoid all dev topics with whole-corpus absence checks.
  Still running: A, C2.
- 2026-11-24: agent C2 done — 50 drafts, verifier clean (30 single_hop, 7
  multi_hop, 5 timeline, 3 social, 5 unanswerable; 13 distinct docs). Flagged
  for review: gC-005/025/042 cite two adjacent ASR chunks for one fact (chunk
  boundary straddle); two quotes normalize ASR damage ("data-centered GPUs"
  -> data-center, "DJX" -> DGX Spark); gC-027 quote has curly quotes that pass
  normalization but are not byte-identical. Independently re-verified B and C:
  both "OK: zero problems". 150/200 drafts on disk. Still running: A.
- 2026-11-24: agent A (glm-5-3) stalled twice, ended both runs with no result
  and no file. Cancelled. Slice 1-1100 reassigned to agent A2
  (deepseek-v4-1-flash, which delivered C2 and D), spawned fresh with an
  explicit "write the file, verify, report only when done" instruction.
- 2026-11-24: A2 (pi/asu/deepseek-v4-1-flash) ran ~20 min with no file written;
  user cancelled it. Slice 1-1100 reassigned to agent A3 on
  opencode-go/deepseek-v4.1-flash at variant=max per user instruction. B, C, D
  remain verified and clean (150 drafts). Waiting only on A3.
- 2026-11-24: A3 DELIVERED: 50 drafts, verifier clean. It caught one
  holdout-gold chunk on its own and replaced it. All four files re-verified
  together (cross-file duplicate check): 200 drafts, mix 120/28/20/12/20,
  difficulty 79/78/43, 0 duplicate qids. Generation phase COMPLETE.
- 2026-11-24: Sol 6.2 review round 1 done (review-round1.md): 109 KEEP,
  61 FIX, 30 DROP out of 200. All verdicts applied mechanically by
  apply_review_round1.py (idempotent; backups in drafts-pre-review-backup/).
  Re-verified all four files clean: 170 drafts remain (A 46, B 36, C 46,
  D 42), 16 unanswerable, 0 duplicate qids. Design fix applied to
  build_sft_dataset.py: completions now cite every gold label present in the
  selected notes, not just the first, per the reviewer's finding.
  NEXT: human review of the 170, then build SFT data and retrain run-0003.
- 2026-11-24: all 170 surviving drafts re-verified clean after applying
  review fixes (apply_review_round1.py; backups in drafts-pre-review-backup/).
  build_sft_from_drafts.py written: builds SFT examples in the exact deployed
  prompt format with 5 shuffled notes (gold + distractors) so the model learns
  note selection, and multi-label completions for multi-hop (the builder fix
  Sol flagged). Output: training/data/gen_sft_train.jsonl (151) and
  gen_sft_val.jsonl (19, >=3 NOT FOUND, split by evidence group). Leakage
  check passed: 0 gold-chunk overlap with dev, holdout, or retired splits;
  0 questions identical to dev. Human-review digest at
  training/question-gen/review-drafts.md (one block per question, strikes go
  in excluded.txt, rerun the builder). Awaiting human review of the digest.
- Quality review complete. The revised digest keeps 114 questions, including
  14 with a `NOT FOUND` answer. The review rewrote questions about using the
  lab and its projects and put 56 draft IDs in `excluded.txt`.
- Rebuilt the generated set with 103 training examples and 11 validation
  examples. All four draft files passed verification. The export check found
  no protected evaluation chunks in the notes and no supporting chunks shared
  across training and validation. The generated files are
  `training/data/gen_sft_train.jsonl` and `training/data/gen_sft_val.jsonl`.
- Applied the independent audit's attribution fixes and removed two more
  drafts. The current set has 112 questions, including 14 with a
  `NOT FOUND` answer. The export has 100 training and 12 validation examples.
