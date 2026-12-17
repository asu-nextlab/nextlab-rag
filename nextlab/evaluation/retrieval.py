"""Compare retrieval methods on the same ordered set of questions."""

import inspect
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

from nextlab.config import read_jsonl, write_json, write_jsonl

from .grading import question_qids
from .interfaces import RetrievalArmConfig, select_baseline


def load_benchmark_questions(path: Path, split: str | None = None) -> list[dict[str, Any]]:
    questions = read_jsonl(Path(path))
    if split is not None:
        questions = [question for question in questions if question.get("split") == split]
    if not questions:
        selection = f" for split {split!r}" if split is not None else ""
        raise ValueError(f"No benchmark questions in {path}{selection}")
    question_qids(questions)
    return questions


def compute_retrieval_metrics(rows: list[dict[str, Any]], *, k: int = 10) -> dict[str, Any]:
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    hit5 = hit10 = recall10 = mrr = both10 = latency = 0.0
    multi_n = 0
    for row in rows:
        gold = set(row["gold"])
        hits = row["hits"]
        overlap10 = len(gold.intersection(hits[:10]))
        hit5 += bool(gold.intersection(hits[:5]))
        hit10 += bool(overlap10)
        recall10 += overlap10 / len(gold) if gold else 0.0
        mrr += next((1 / rank for rank, chunk in enumerate(hits[:k], 1) if chunk in gold), 0.0)
        if len(gold) > 1:
            multi_n += 1
            both10 += overlap10 == len(gold)
        latency += row.get("latency_ms", 0.0)
    n = len(rows)
    return {
        "n": n,
        "hit5": hit5 / n if n else 0.0,
        "hit10": hit10 / n if n else 0.0,
        "recall10": recall10 / n if n else 0.0,
        "mrr": mrr / n if n else 0.0,
        "multi_n": multi_n,
        "both10": both10 / multi_n if multi_n else 0.0,
        "mean_latency_ms": latency / n if n else 0.0,
    }


def _build_pipeline(arm: RetrievalArmConfig, repo_root: Path | None):
    from nextlab.config import merge_config
    from nextlab.rag import RagConfig, RagPipeline

    config = merge_config(
        RagConfig,
        cli_overrides={
            "repo_root": repo_root,
            "rag_dir": arm.rag_dir,
            "dataset_dir": arm.dataset_dir,
            "embedder": arm.embedder,
            "embedding_model": arm.embedding_model,
            "embedding_dim": arm.embedding_dim,
            "retrieval_mode": arm.retrieval_mode,
            "reranker": arm.reranker,
            "rerank_model": arm.rerank_model,
            "top_k": arm.top_k,
            "candidate_limit": arm.candidate_limit,
            "rerank_limit": arm.rerank_limit,
            "max_per_doc": arm.max_per_doc,
        },
    )
    return RagPipeline(config)


def _retrieve(pipeline: Any, question: str, arm: RetrievalArmConfig) -> list[dict[str, Any]]:
    if callable(pipeline):
        return pipeline(question, arm)
    search_fn = pipeline.search
    params = inspect.signature(search_fn).parameters
    if "top_k" in params:
        return search_fn(
            question,
            top_k=arm.top_k,
            retrieval_mode=arm.retrieval_mode,
            rerank=arm.reranker != "none",
            candidate_limit=arm.candidate_limit,
            rerank_limit=arm.rerank_limit,
            max_per_doc=arm.max_per_doc,
        )
    kwargs: dict[str, Any] = {}
    if "limit" in params:
        kwargs["limit"] = arm.top_k
    if "candidate_limit" in params:
        kwargs["candidate_limit"] = max(arm.candidate_limit, arm.top_k)
    if "retrieval_mode" in params:
        kwargs["retrieval_mode"] = arm.retrieval_mode
    if "text_query" in params:
        kwargs["text_query"] = None
    return search_fn(question, **kwargs)


def evaluate_retrieval_arms(
    questions: list[dict[str, Any]],
    arms: list[RetrievalArmConfig],
    *,
    pipelines: Mapping[str, Any] | None = None,
    repo_root: Path | None = None,
    output_dir: Path | None = None,
    baseline_arm: str | None = None,
) -> dict[str, Any]:
    question_qids(questions)
    selected = [question for question in questions if question.get("gold_chunk_ids")]
    if not selected:
        raise ValueError("No benchmark questions have gold chunks")
    baseline = select_baseline([arm.name for arm in arms], baseline_arm)
    summaries = {}
    arm_rows = {}
    for arm in arms:
        pipeline = (pipelines or {}).get(arm.name)
        if pipeline is None:
            pipeline = _build_pipeline(arm, repo_root)
        rows = []
        groups = defaultdict(list)
        for question in selected:
            start = perf_counter()
            hits = _retrieve(pipeline, question["question"], arm)[:arm.top_k]
            latency_ms = (perf_counter() - start) * 1_000
            question_type = question.get("question_type") or "unknown"
            row = {
                "qid": str(question["qid"]),
                "question_type": question_type,
                "gold": question["gold_chunk_ids"],
                "hits": [hit["chunk_id"] for hit in hits],
                "scores": [
                    hit.get("rerank_score") if hit.get("rerank_score") is not None else hit.get("score")
                    for hit in hits
                ],
                "latency_ms": latency_ms,
            }
            rows.append(row)
            groups[question_type].append(row)
        arm_rows[arm.name] = rows
        summaries[arm.name] = {
            "overall": compute_retrieval_metrics(rows),
            "by_type": {name: compute_retrieval_metrics(group) for name, group in groups.items()},
        }

    # On the same questions, a difference of means equals the mean paired difference.
    baseline_metrics = summaries[baseline]["overall"]
    deltas = {
        name: {
            "n_paired": len(selected),
            **{metric: summary["overall"][metric] - baseline_metrics[metric] for metric in ("hit5", "hit10", "mrr")},
        }
        for name, summary in summaries.items()
        if name != baseline
    }
    result = {
        "n_questions": len(selected),
        "baseline_arm": baseline,
        "arms": summaries,
        "paired_deltas": deltas,
    }
    if output_dir is not None:
        output_dir = Path(output_dir)
        for name, rows in arm_rows.items():
            write_jsonl(output_dir / "retrieval" / f"{name}.jsonl", rows)
        write_json(output_dir / "retrieval-comparison.json", result)
        (output_dir / "retrieval-comparison.md").write_text(render_markdown(result), encoding="utf-8")
    return result


def render_markdown(result: Mapping[str, Any]) -> str:
    lines = [
        "# Retrieval comparison",
        "",
        "| Arm | Question type | N | Hit@5 | Hit@10 | Recall@10 | MRR@10 | Multi-chunk N | All gold@10 | Mean latency (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, arm in result["arms"].items():
        for question_type, row in [("All", arm["overall"]), *arm["by_type"].items()]:
            lines.append(
                f"| {name} | {question_type} | {row['n']} | {row['hit5']:.1%} | {row['hit10']:.1%} "
                f"| {row['recall10']:.1%} | {row['mrr']:.3f} | {row['multi_n']} | {row['both10']:.1%} "
                f"| {row['mean_latency_ms']:.2f} |"
            )
    if result["paired_deltas"]:
        lines.extend([
            "",
            f"## Paired deltas vs {result['baseline_arm']}",
            "",
            "| Arm | Paired questions | Hit@5 | Hit@10 | MRR@10 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for name, row in result["paired_deltas"].items():
            lines.append(
                f"| {name} | {row['n_paired']} | {row['hit5']:+.1%} | {row['hit10']:+.1%} | {row['mrr']:+.3f} |"
            )
    return "\n".join(lines) + "\n"
