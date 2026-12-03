# Evaluation status and next steps

Updated 2026-12-02. The benchmark is version 3.0: 70 active dev questions
in `eval/questions.v3.jsonl`, a 24-question fresh set independent of the test
split and training data, a 30-question comparison-only test split in the same
file, and a 30-question clean candidate holdout in `eval/holdout.v4.jsonl`.
Older test splits are kept for historical comparison only. Collection remains
paused.

## Split status (2026-12-02)

The 30-question `test` split in `eval/questions.v3.jsonl` is now
comparison-only. Every test row carries `comparison_only: true` and a
`retirement_reason`, and the rows are kept for historical comparisons. The split
is contaminated: 20 of 27 answerable rows share a gold document with dev,
q095/h028 and q064/h023 are semantic duplicates, h011/h018 ask overlapping
facts, and the split has been scored at least five times. Do not tune on it, and
do not present a new run on it as a clean holdout.

New estimates use `eval/holdout.v4.jsonl`: 30 questions (27 answerable, 3
unanswerable) built from documents that no dev, fresh, or training row uses.
The holdout is a clean candidate that needs human review before its first use.
`training/check_training_leakage.py` enforces zero exact-question and zero
gold-chunk overlap between the active training files and the eval sets.

## Benchmark

Version 3.0 has 70 active dev questions and 30 comparison-only test questions
in `eval/questions.v3.jsonl`, 24 fresh questions in `eval/fresh.v3.jsonl` that
are independent of the test split and training data, and 30 clean candidate
holdout questions in `eval/holdout.v4.jsonl`. Dev covers single-hop, multi-hop,
transcript, social, timeline, unanswerable, and incomplete-capture cases. The v3
test split has 27 answerable and 3 unanswerable questions. It is contaminated
and kept for comparison only. The fresh set has no gold chunk or document
overlap with the 100-question set or with any active or quarantined training
file. The holdout has no gold chunk or document overlap with dev, fresh, test,
or training; it has 27 answerable and 3 unanswerable rows and needs human review
before first use.

The local `eval/manifest.json` (version 3.0) records the v2.3 corpus counts,
split status, benchmark hashes, retired files, and absence rechecks. The SHA-256
of `eval/questions.v3.jsonl` is
`fadbdb910a8ed9caf79758f2f0ddb2cdab1b802327af3aa43647dc7edf046bf3`.
`eval/questions.jsonl` is the retired v2.0 file. Keep test and holdout questions
out of retrieval tuning, prompt tuning, and fine-tuning. This also covers
training-data generation: any script or model that drafts new training questions
may read the corpus and the dev split, never `eval/fresh.v3.jsonl` or
`eval/holdout.v4.jsonl`. The retired splits are
`eval/retired-test-v1.jsonl` and `eval/holdout-v2.jsonl`, kept for audit only.

With 30 holdout questions, one question changes the score by 3.3 points. Report
confidence intervals and paired comparisons. A fresh 100-question test set would
be needed to detect differences smaller than about 10 points.

## Retrieval decision

Keep `BAAI/bge-small-en-v1.5` with 384-dimensional passages and hybrid retrieval.
Search runs dense and BM25 queries separately, fuses them with reciprocal rank
fusion, and reranks the top 50 with `BAAI/bge-reranker-v2-m3-int8`. Retrieval is scored at
top 10; the Qwen answer prompt passes the top 5 to the model.

The table below gives historical dev results on the v2.0 question wording. It
covers 63 questions with gold evidence, 59 answerable and 4 incomplete-capture.
These results and the test numbers below predate the v2.3 corpus and the v3
benchmark, so they are not directly comparable to new runs.

| Configuration | hit@5 | hit@10 | MRR | both chunks@10 |
| --- | ---: | ---: | ---: | ---: |
| Dense + BM25, no reranker | 82.5% | 93.7% | 0.627 | 41.2% |
| + `bge-reranker-base` | 90.5% | 96.8% | 0.750 | 47.1% |
| + `bge-reranker-v2-m3-int8` | 93.7% | 96.8% | 0.767 | 58.8% |
| BM25-heavy RRF, bge base | 90.0% | 95.0% | 0.748 | 43.8% |

The v2-m3 reranker adds 11 points at top 5 and 3 points at top 10, raises MRR
by 0.14, and raises multi-hop both-chunk coverage from 47.1% to 58.8%. A larger
bge-base embedding and sentence-aware chunking did not justify a switch.
Document caps, document-first BM25, and regex multi-query expansion did not
improve multi-hop coverage, so the default does not use them.

The historical v2.0 30-question test split was scored with the same
configuration: hit@5 92.6%, hit@10 96.3%, MRR 0.775, and multi-hop
both-chunk@10 50.0% over 8 questions. The v2-m3 reranker raises test MRR from
0.702 to 0.775 and both-chunk coverage from 37.5% to 50.0% against the bge-base
run. The reranker was selected on dev before it was checked on test.

The old test split stays frozen for comparison, but it is not blind. It has
been used five times: bge-base retrieval, an earlier answer run with per-item
review, v2-m3 retrieval, Qwen RAG, and Qwen closed book. It is a fixed
comparison set, not an untouched holdout. Both old test splits are
comparison-only; a new question set is required for a pristine final estimate,
and that set is `eval/holdout.v4.jsonl`.

The two remaining dev misses are a transcript chunk whose ASR wording hides
the answer and an annual-report table chunk that loses the queried entity. They
are recorded in the retrieval run output rather than tuned away.

## Answer quality

Qwen3.5-0.8B is the primary answer model. LFM3-1.7B is a future larger-model
ceiling only; it is not part of the current results.

The full-chunk run removes the 1,200-character cap. It gives the prompt up to
five full chunks and uses the same reranker, one worked example, one label, and
the same cleaner. The earlier capped run is kept as a labelled comparison.

Historical answer-quality results on the v2.0 question wording:

| Qwen RAG run | Dev auto | Dev adjudicated | Dev pure refusals | Dev incomplete | Dev misleading | Test auto | Test adjudicated | Test refusals | Test misleading |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,200-character cap | 31 / 59 | 37 / 59 | 7 / 7 | 2 / 4 | 2 | 10 / 27 | 16 / 27 | 3 / 3 | 0 |
| Full chunks | 32 / 59 | 39 / 59 | 5 / 7 | 2 / 4 | 4 | 9 / 27 | 16 / 27 | 3 / 3 | 0 |

Full chunks are not a clear win. On dev, four questions improved and three got
worse, a net gain of one automatic answer. It recovered facts that were past the
old cutoff, but it also made the model answer some questions it should have
refused. Pure-unanswerable refusals fell from 7 / 7 to 5 / 7, and misleading
answers rose from 2 to 4. On test, automatic answers fell from 10 to 9 and the
adjudicated score was unchanged at 16 / 27.

Those recorded automatic scores used the old alias-substring scorer. They are
historical and are not directly comparable to the required-fact scorer added on
2026-12-02. The table above is a historical result on the v2.0 question wording,
not a v3 result. The higher number is agent-adjudicated, not human review. The
95% intervals for the full-chunk run are 42-66% dev automatic, 53-77% dev
adjudicated, 19-52% test automatic, and 41-75% test adjudicated. With 27 test
questions, small differences are noise.

The current grader is `eval/grade_answers.py`. It requires every
`required_facts` group to match on token boundaries, so a partial multi-part
answer no longer passes. It scores citation validity and abstention separately:
a citation-format failure no longer rewrites an answer into a refusal. It
reports scored-only rates and strict rates; strict rates count missing, timed
out, truncated, and errored rows as wrong, and the CLI exits nonzero when any
such row exists unless `--allow-errors` is explicit.

The old test split is frozen but reused. It has been scored several times, so it
is a fixed comparison set, not a blind holdout. The v3 dev split and fresh set
are active; the clean candidate holdout is `eval/holdout.v4.jsonl`.

## Next work

1. Improve multi-hop answer generation. A two-stage note selector helped one
   question in a four-question check but doubled latency. Test it on all 16 dev
   multi-hop questions before changing the default.
2. Decide whether parent-chunk expansion improves answers when retrieval
   already returns the right chunk. It does not change hit@k.
3. Review the two retrieval misses and decide whether query expansion is worth
   the latency. Do not tune on the test split or the holdout.

## What belongs in Git

This public repository keeps this summary. `eval/` contains source quotations,
answers, drafts, and detailed results and is ignored. Keep those artifacts with
the private corpus and review redistribution rights before publishing passages,
answers, or detailed reviews. Ignoring local files does not back them up.
