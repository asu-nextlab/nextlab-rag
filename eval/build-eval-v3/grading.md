# Grading method

This run scores the 70 `dev` rows in `eval/questions.v3.jsonl`. It does not use the 30 comparison-only test rows, `eval/fresh.v3.jsonl`, or `eval/holdout.v4.jsonl`.

## Correctness

`eval/grade_answers.py` is the grader. Each answerable question carries one or more `required_facts` groups. A group passes when at least one `any_of` alias appears on a token boundary in the normalized answer and is not inside a short negation window. A group fails if the answer contains any alias in `forbidden_any_of`. Every group must pass. There is no partial credit.

The normalization lowercases, removes citation labels, expands small number words, and treats hyphens, dashes, commas in numbers, `%`, `$`, and `&` consistently. A bare correct number still passes. An answer made only of five or more number tokens fails as a numeric salad.

A partial answer fails. If a question needs a project and a date, an answer with only the project scores 0 even when the project is correct. The grader does not infer missing facts and does not use aliases from a model answer.

Unanswerable and incomplete-capture rows have `required_facts: []`. They score correct only for a real textual refusal, such as "The corpus does not establish this" or "NOT FOUND". A short factual answer scores 0 even if it is cautious. A refusal that also states a numeric guess is not a refusal.

## Citation validity

Citation validity is separate from correctness. `grade_answers.py` records:

- `citation_valid`: at least one citation label exists and every cited label names a retrieved source. It does not require every sentence to be cited and does not check whether the cited passage supports the sentence.
- `citation_gold_overlap`: at least one cited chunk is a gold chunk for the question.
- `citation_gold_all`: every gold chunk is cited.
- `citation_support`: always `null` with status `not_scored`.

A failed citation check never changes the answer text and never turns a substantive answer into a refusal.

The runner maps `citation_valid` to a binary metric. A real refusal makes no citation claim, so the runner records `citation_valid: 1` for it by convention. The summary reports the citation-valid rate over answers that make a citation claim separately, with the refusal count excluded. Treat the report column as structural validity only.

Citation support still needs a judge or a human. Gold overlap is not support: a cited gold chunk can be cited for the wrong claim, and a non-gold chunk can support a correct answer.

## Strict rates

Strict rates use every selected question as the denominator and count missing, failed, timed-out, and truncated rows as wrong. They are the rates to quote for a complete run.

The runner also prints scored-only rates where useful, but those hide plumbing failures. Do not compare a strict rate with a scored-only rate from another run.

A truncated response is written to `results.jsonl` with `status: "truncated"` and an empty grade. The report counts it and leaves it out of the displayed mean. The strict summary counts it wrong. A serving error, timeout, missing prediction, duplicate prediction, or grader rejection goes to `errors.jsonl` with a failure class and never occupies a result row.

## Runner inputs

Prepared retrieval JSON uses the `eval/answer_eval.py` shape:

```json
{
  "questions": "eval/questions.v3.jsonl",
  "question_hash": "...",
  "split": "dev",
  "items": {
    "q001": {
      "qid": "q001",
      "question": "...",
      "question_type": "single_hop",
      "answer": "...",
      "required_facts": [{"fact": "year", "any_of": ["2021"]}],
      "answerable": true,
      "gold_chunk_ids": ["..."],
      "sources": [
        {"id": "S1", "chunk_id": "...", "doc_id": "...", "title": "...", "passage_text": "..."}
      ]
    }
  }
}
```

A flat `{qid: item}` map also works. The `sources` list is the retrieval context and supplies the `[S1]` labels. If the prepared metadata carries `question_hash`, the runner refuses a file whose hash does not match the question file.

Predictions are JSONL, one row per qid:

```json
{"qid":"q001","status":"ok","answer":"Around 50 students. [S1]","model":"Qwen3.5-0.8B+adapter","usage":{"input_tokens":900,"output_tokens":18},"latency_s":1.4,"stop_reason":"stop"}
```

Required fields:

- `qid`
- an answer in `answer`, `final_answer`, `cleaned_answer`, or `raw_answer`

Optional fields:

- `status`: `ok`, `truncated`, `error`, or `timeout`; missing status means `ok`
- `model`, `usage`, `latency_s`, `stop_reason`, `error`
- `messages`: the exact system/user/assistant turns used for the model call
- `system_prompt` and `user_prompt`: used when `messages` is absent
- `source_ids`: the labels the model saw, used to rebuild a shorter trace prompt

If no prompt fields are present, the runner rebuilds the production compact prompt from the prepared sources. `meta.prompt_source` is `prediction_messages`, `prediction_prompts`, or `reconstructed_compact`. Include `messages` in the prediction export if the exact prompt text matters for audit.

`usage` accepts `input_tokens`/`output_tokens` or `prompt_tokens`/`completion_tokens`. The runner records what the prediction provides. It does not invent model names, token counts, latency, or answers.

The adapter does not call a model, so it cannot enforce a wall-clock ceiling, retry backoff, or a served-model assertion. The generation runner must record those outcomes in its prediction rows before this adapter sees them.

## Outputs

`runner.py` writes:

- `<flow>/<variant>/results.jsonl`: one row per scorable case, with `prompt_id`, `prompt`, `tags`, `status`, `stop_reason`, `grade` (`correct` and `citation_valid`), `model`, `usage`, and `perf`.
- `<flow>/<variant>/traces/<qid>_rep0.json`: system, user, and assistant turns.
- `<flow>/<variant>/errors.jsonl`: failed attempts and missing rows, with a failure class.
- `<flow>/<variant>/summary.json`: counts, strict rates, and the citation-claim rate.
- `<flow>/_state.json`: report metrics, perf fields, split ids, and a content hash.

The report builder reads these files directly. The lite builder shows the primary metric and links each case to its trace.

## What this does not measure

- Semantic citation support.
- Answer fluency, length, or style.
- Retrieval hit rate, except through `citation_gold_overlap` in `meta`.
- Whether the model's answer generalizes beyond the dev set.
- The holdout. That set gets one run after settings are frozen and needs human review before first use.

## Retrieval variant for the 2026-12-02 baseline

The baseline that populated `report.html` used fixed dense plus BM25 RRF retrieval, top 10, without the cross-encoder reranker. The same retrieved sources were used for every experiment arm so the fine-tuning comparison isolates generation. Production retrieval with `BAAI/bge-reranker-v2-m3-int8` should score higher; do not read the 54.3% strict dev result as the production baseline.
