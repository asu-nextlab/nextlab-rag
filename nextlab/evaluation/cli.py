"""Compare retrieval results and grade benchmark answers."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from nextlab.config import ConfigError, load_config_file, merge_config, resolve_backend_layers

from . import answers, grading, retrieval
from .interfaces import EMBEDDERS, RETRIEVAL_MODES, AnswerArmConfig, EvalConfig, RetrievalArmConfig
from .pipeline import EvaluationPipeline

_EVAL_ENV = {
    "questions_path": "NEXTLAB_EVAL_QUESTIONS_PATH",
    "split": "NEXTLAB_EVAL_SPLIT",
    "output_dir": "NEXTLAB_EVAL_OUTPUT_DIR",
    "baseline_arm": "NEXTLAB_EVAL_BASELINE_ARM",
    "bootstrap_reps": "NEXTLAB_EVAL_BOOTSTRAP_REPS",
    "seed": "NEXTLAB_EVAL_SEED",
}
_INDEX_ENV = {"rag_dir": "NEXTLAB_RAG_DIR", "dataset_dir": "NEXTLAB_DATASET_DIR"}
_ANSWER_ENV = {
    **_INDEX_ENV,
    "base_url": "NEXTLAB_RAG_BASE_URL",
    "model": "NEXTLAB_RAG_MODEL",
    "api_key": "NEXTLAB_RAG_API_KEY",
    "model_path": "NEXTLAB_MODEL_PATH",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nextlab eval", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("retrieval", help="Compare retrieval arms")
    generate = commands.add_parser("answers", help="Generate and compare answers")
    grade = commands.add_parser("grade", help="Grade one file of answers")
    compare = commands.add_parser("compare", help="Compare files of predictions")
    for command in (search, generate, grade, compare):
        command.add_argument("--config", type=Path)
        command.add_argument("--questions", dest="questions_path", type=Path)
        command.add_argument("--split")
        command.add_argument("--out-dir", dest="output_dir", type=Path)
        command.add_argument("--json", action="store_true", help="Print the result as JSON")
    for command in (search, generate, compare):
        command.add_argument("--baseline", dest="baseline_arm")
    for command in (generate, compare):
        command.add_argument("--bootstrap-reps", type=int)
        command.add_argument("--seed", type=int)
    search.add_argument("--mode", action="append", choices=RETRIEVAL_MODES)
    search.add_argument("--rag-dir", type=Path)
    search.add_argument("--dataset-dir", type=Path)
    search.add_argument("--embedder", choices=EMBEDDERS)
    search.add_argument("--embedding-dim", type=int)
    search.add_argument("--top-k", type=int)
    search.add_argument("--rerank", dest="reranker", action="store_const", const="cross_encoder")
    grade.add_argument("--answers", type=Path, required=True)
    grade.add_argument("--allow-errors", action="store_true")
    compare.add_argument("--arm", "--arm-predictions", "--arms", action="append", metavar="NAME=PREDICTIONS_JSONL")
    return parser


def _arm_tables(data: dict[str, Any], key: str) -> list[dict[str, Any]]:
    rows = data.pop(key, [])
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ConfigError(f"{key} must be a list of config objects")
    return rows


def _resolve_config(args: argparse.Namespace) -> EvalConfig:
    data = load_config_file(args.config, section="eval") if args.config else {}
    env = {key: os.environ.get(name) or None for key, name in _EVAL_ENV.items()}
    cli = {key: getattr(args, key, None) for key in _EVAL_ENV}
    for key in ("bootstrap_reps", "seed"):
        if env[key] is not None and cli[key] is None:
            try:
                env[key] = int(env[key])
            except ValueError as exc:
                raise ConfigError(f"{_EVAL_ENV[key]} must be an integer") from exc
    index_env = {key: os.environ.get(name) or None for key, name in _INDEX_ENV.items()}
    answer_env = {key: os.environ.get(name) or None for key, name in _ANSWER_ENV.items()}
    arm_rows = _arm_tables(data, "retrieval_arms")
    answer_rows = _arm_tables(data, "answer_arms")
    if args.command == "retrieval":
        arm_flags = {
            key: getattr(args, key)
            for key in ("rag_dir", "dataset_dir", "embedder", "embedding_dim", "top_k", "reranker")
        }
        if args.mode:
            configured = {}
            for row in arm_rows:
                arm = merge_config(RetrievalArmConfig, file_data=row, env_overrides=index_env, cli_overrides=arm_flags)
                if arm.name in configured:
                    raise ConfigError("Arm names must be unique")
                configured[arm.name] = row
            arm_rows = [
                {**configured.get(mode, {"name": mode}), "retrieval_mode": mode}
                for mode in args.mode
            ]
            if data.get("baseline_arm") not in args.mode and env["baseline_arm"] is None and cli["baseline_arm"] is None:
                data.pop("baseline_arm", None)
        elif not arm_rows:
            arm_rows = [{"name": "hybrid"}]
        data["retrieval_arms"] = [
            merge_config(RetrievalArmConfig, file_data=row, env_overrides=index_env, cli_overrides=arm_flags)
            for row in arm_rows
        ]
    else:
        data["retrieval_arms"] = [merge_config(RetrievalArmConfig, file_data=row) for row in arm_rows]

    resolved_answer_arms = []
    for row in answer_rows:
        row_layer = dict(row)
        if args.command == "answers":
            env_layer = dict(answer_env)
            arm_backend = row_layer.get("backend", "openai")
            if arm_backend == "hf":
                env_layer.pop("base_url", None)
                env_layer.pop("api_key", None)
                if row_layer.get("model_path") is not None:
                    env_layer.pop("model_path", None)
            elif arm_backend == "openai":
                env_layer.pop("model_path", None)
            resolve_backend_layers((row_layer, env_layer))
            resolved_answer_arms.append(
                merge_config(AnswerArmConfig, file_data=row_layer, env_overrides=env_layer)
            )
        else:
            resolved_answer_arms.append(merge_config(AnswerArmConfig, file_data=row_layer))
    data["answer_arms"] = resolved_answer_arms
    return merge_config(EvalConfig, file_data=data, env_overrides=env, cli_overrides=cli)


def _prediction_files(specs: list[str] | None) -> dict[str, Path] | None:
    if specs is None:
        return None
    files = {}
    for spec in specs:
        name, separator, path = spec.partition("=")
        if not separator or not name or not path:
            raise ValueError(f"Expected NAME=PREDICTIONS_JSONL for --arm, got {spec!r}")
        if name in files:
            raise ValueError(f"Duplicate arm name {name!r}")
        files[name] = Path(path)
    return files


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        pipeline = EvaluationPipeline(_resolve_config(args))
        if args.command == "retrieval":
            result = pipeline.run_retrieval()
            render = retrieval.render_markdown
        elif args.command == "grade":
            result = pipeline.grade_file(args.answers)
            render = grading.render_markdown
        elif args.command == "answers":
            result = pipeline.run_answers()
            render = answers.render_markdown
        else:
            result = pipeline.compare_prediction_files(_prediction_files(args.arm))
            render = answers.render_markdown
        print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else render(result).rstrip())
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.command == "grade" and result["errors"] and not args.allow_errors:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
