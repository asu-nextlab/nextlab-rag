"""Generate and compare answers on a fixed benchmark."""

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from hashlib import sha256
from math import ceil
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter
from typing import Any

from nextlab.config import read_jsonl, redact_secrets, write_json, write_jsonl

from . import grading
from .interfaces import AnswerArmConfig, select_baseline
from .retrieval import load_benchmark_questions as load_benchmark_questions

_CLOSED_BOOK_PROMPT = "Answer the question briefly. If you do not know the answer, say 'I don't know.'"


def _rag_config(arm: AnswerArmConfig, repo_root: Path | None):
    from nextlab.config import merge_config
    from nextlab.rag import RagConfig

    return merge_config(
        RagConfig,
        cli_overrides={
            "repo_root": repo_root,
            "rag_dir": arm.rag_dir,
            "dataset_dir": arm.dataset_dir,
            "retrieval_mode": arm.retrieval_mode,
            "reranker": arm.reranker,
            "rerank_model": arm.rerank_model,
            "top_k": arm.top_k,
            "prompt_style": arm.prompt_style,
            "backend": arm.backend,
            "base_url": arm.base_url,
            "model": arm.model,
            "api_key": arm.api_key,
            "model_path": arm.model_path,
        },
    )


def run_answer_arm(
    questions: list[dict[str, Any]],
    arm: AnswerArmConfig,
    *,
    pipeline: Any | None = None,
    backend: Any | None = None,
    repo_root: Path | None = None,
) -> list[dict[str, Any]]:
    qids = grading.question_qids(questions)
    if arm.predictions_file is not None:
        predictions = read_jsonl(arm.predictions_file)
        grading.index_predictions(predictions, set(qids))
        return predictions

    if arm.mode == "rag" and pipeline is None:
        from nextlab.rag import RagPipeline

        pipeline = RagPipeline(_rag_config(arm, repo_root), backend=backend)
    elif arm.mode == "closed_book" and backend is None:
        from nextlab.rag.adapters import build_rag_backend

        backend = build_rag_backend(_rag_config(arm, repo_root))

    predictions = []
    for qid, question in zip(qids, questions, strict=True):
        start = perf_counter()
        try:
            if arm.mode == "rag":
                row = dict(pipeline.answer(
                    question["question"],
                    top_k=arm.top_k,
                    retrieval_mode=arm.retrieval_mode,
                    rerank=arm.reranker != "none",
                    prompt_style=arm.prompt_style,
                    clean=arm.clean,
                ))
                row.setdefault("answer", "")
                row.setdefault("raw_answer", row["answer"])
                row.setdefault("sources", [])
                row.setdefault(
                    "cited_ids",
                    list(dict.fromkeys(label.upper() for label in grading.CITATION_RE.findall(row["answer"] or ""))),
                )
            else:
                answer = backend.generate(
                    [{"role": "system", "content": _CLOSED_BOOK_PROMPT},
                     {"role": "user", "content": question["question"]}],
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=160,
                )
                row = {"answer": answer, "raw_answer": answer, "sources": [], "cited_ids": []}
            row.setdefault("status", "ok")
        except Exception as exc:
            message = str(exc)
            if arm.api_key:
                message = message.replace(arm.api_key, "[REDACTED]")
            row = {
                "status": "error",
                "error": f"{type(exc).__name__}: {message}",
                "answer": "",
                "raw_answer": "",
                "sources": [],
                "cited_ids": [],
            }
        row.update(qid=qid, arm=arm.name, elapsed_seconds=perf_counter() - start)
        predictions.append(row)
    return predictions


def paired_bootstrap_ci(
    diffs: list[int], *, reps: int = 2000, seed: int = 0,
) -> tuple[float, float, float]:
    if type(reps) is not int or reps < 1:
        raise ValueError("bootstrap reps must be a positive integer")
    if not diffs:
        return 0.0, 0.0, 0.0
    rng = Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return mean(diffs), means[ceil(0.025 * reps) - 1], means[ceil(0.975 * reps) - 1]


def _primary(row: Mapping[str, Any]) -> int:
    return int(
        row["status"] == "ok" and row["correct"] and (not row["answerable"] or row["citation_valid"] is not False)
    )


def compare_answer_arms(
    questions: list[dict[str, Any]],
    arm_predictions: Mapping[str, list[dict[str, Any]]],
    *,
    baseline_arm: str | None = None,
    bootstrap_reps: int = 2000,
    seed: int = 0,
    output_dir: Path | None = None,
    arm_configs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    qids = grading.question_qids(questions)
    if not qids:
        raise ValueError("At least one benchmark question is required")
    if type(bootstrap_reps) is not int or bootstrap_reps < 1:
        raise ValueError("bootstrap reps must be a positive integer")
    baseline = select_baseline(list(arm_predictions), baseline_arm)
    scores = {}
    primary = {}
    summaries = {}
    for name, predictions in arm_predictions.items():
        result = grading.grade_rows(questions, predictions)
        scores[name] = result
        scored = {row["qid"]: _primary(row) for row in result["rows"]}
        primary[name] = [scored.get(qid, 0) for qid in qids]
        summaries[name] = {
            **result["summary"],
            "primary_correct": sum(primary[name]),
            "primary_n": len(qids),
            "primary_rate": mean(primary[name]),
        }

    deltas = {}
    for name, arm_scores in primary.items():
        if name == baseline:
            continue
        diffs = [score - base for score, base in zip(arm_scores, primary[baseline], strict=True)]
        delta, lo, hi = paired_bootstrap_ci(diffs, reps=bootstrap_reps, seed=seed)
        deltas[name] = {
            "n_paired": len(qids),
            "mean_delta": delta,
            "ci_lo": lo,
            "ci_hi": hi,
            "significant": lo > 0 or hi < 0,
        }
    comparison = {
        "grader_version": grading.GRADER_VERSION,
        "n_questions": len(qids),
        "baseline_arm": baseline,
        "bootstrap_reps": bootstrap_reps,
        "seed": seed,
        "arms": summaries,
        "paired_deltas": deltas,
    }
    if output_dir is not None:
        output_dir = Path(output_dir)
        for name, predictions in arm_predictions.items():
            write_jsonl(output_dir / "predictions" / f"{name}.jsonl", predictions)
            write_json(output_dir / "scores" / f"{name}.json", scores[name])
        benchmark = json.dumps(questions, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        write_json(output_dir / "manifest.json", {
            "benchmark_sha256": sha256(benchmark.encode("utf-8")).hexdigest(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "n_questions": len(qids),
            "grader_version": grading.GRADER_VERSION,
            "baseline_arm": baseline,
            "bootstrap_reps": bootstrap_reps,
            "seed": seed,
            "arm_configs": redact_secrets({name: (arm_configs or {}).get(name, {}) for name in arm_predictions}),
        })
        write_json(output_dir / "comparison.json", comparison)
        (output_dir / "comparison.md").write_text(render_markdown(comparison), encoding="utf-8")
    return comparison


def render_markdown(result: Mapping[str, Any]) -> str:
    lines = [
        "# Answer comparison",
        "",
        "The primary rate counts correct answers with valid citations where applicable. Missing and failed answers count as wrong.",
        "",
        "| Arm | Primary | Required-fact grade (strict) | Missing or failed | Valid citations | Gold citation overlap |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in result["arms"].items():
        lines.append(
            f"| {name} | {row['primary_correct']}/{row['primary_n']} ({row['primary_rate']:.1%}) "
            f"| {row['strict_overall_rate']:.1%} | {row['n_missing_or_failed']} "
            f"| {row['citation_valid']}/{row['citation_valid_n']} "
            f"| {row['citation_gold_overlap']}/{row['citation_gold_overlap_n']} |"
        )
    if result["paired_deltas"]:
        lines.extend([
            "",
            f"## Paired deltas vs {result['baseline_arm']}",
            "",
            "| Arm | Paired questions | Mean delta | Bootstrap 95% CI | Significant |",
            "| --- | ---: | ---: | ---: | --- |",
        ])
        for name, row in result["paired_deltas"].items():
            significant = "yes" if row["significant"] else "no"
            lines.append(
                f"| {name} | {row['n_paired']} | {row['mean_delta']:+.3f} "
                f"| [{row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}] | {significant} |"
            )
    return "\n".join(lines) + "\n"
