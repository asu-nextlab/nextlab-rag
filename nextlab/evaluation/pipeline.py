"""Run retrieval and answer evaluations from benchmark files."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from nextlab.config import write_json, write_jsonl

from . import grading
from .answers import compare_answer_arms, run_answer_arm
from .interfaces import AnswerArmConfig, EvalConfig, select_baseline
from .retrieval import evaluate_retrieval_arms, load_benchmark_questions


class EvaluationPipeline:
    def __init__(self, config: EvalConfig, *, repo_root: Path | None = None):
        self.config = config
        self.repo_root = Path.cwd() if repo_root is None else Path(repo_root)

    def _questions(self) -> list[dict[str, Any]]:
        return load_benchmark_questions(self.config.questions_path, self.config.split)

    def run_retrieval(self, *, pipelines: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return evaluate_retrieval_arms(
            self._questions(), self.config.retrieval_arms, pipelines=pipelines,
            repo_root=self.repo_root, output_dir=self.config.output_dir, baseline_arm=self.config.baseline_arm,
        )

    def run_answers(
        self,
        *,
        pipelines: Mapping[str, Any] | None = None,
        backends: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._run_answer_comparison(self.config.answer_arms, pipelines=pipelines, backends=backends)

    def grade_file(self, answers_path: Path) -> dict[str, Any]:
        questions = self._questions()
        errors: list[dict[str, Any]] = []
        predictions = grading.load_jsonl(Path(answers_path), parse_errors=errors)
        result = grading.grade_rows(questions, predictions, parse_errors=errors)
        result["inputs"] = {
            "questions": str(self.config.questions_path),
            "answers": str(answers_path),
            "split": self.config.split,
        }
        write_json(self.config.output_dir / "scores.json", result)
        write_jsonl(self.config.output_dir / "errors.jsonl", result["errors"])
        (self.config.output_dir / "scores.md").write_text(grading.render_markdown(result), encoding="utf-8")
        return result

    def compare_prediction_files(self, files: Mapping[str, Path] | None = None) -> dict[str, Any]:
        if files is None:
            arms = self.config.answer_arms
        else:
            configured = {arm.name: arm for arm in self.config.answer_arms}
            arms = [
                replace(configured[name], predictions_file=path)
                if name in configured
                else AnswerArmConfig(name=name, predictions_file=path)
                for name, path in files.items()
            ]
        for arm in arms:
            if arm.predictions_file is None:
                raise ValueError(f"Arm {arm.name!r} needs a predictions file")
        return self._run_answer_comparison(arms)

    def _run_answer_comparison(
        self,
        arms: list[AnswerArmConfig],
        *,
        pipelines: Mapping[str, Any] | None = None,
        backends: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        questions = self._questions()
        baseline = select_baseline([arm.name for arm in arms], self.config.baseline_arm)
        grading.validate_questions(questions)
        predictions = {
            arm.name: run_answer_arm(
                questions, arm, pipeline=(pipelines or {}).get(arm.name), backend=(backends or {}).get(arm.name),
                repo_root=self.repo_root,
            )
            for arm in arms
        }
        return compare_answer_arms(
            questions, predictions, baseline_arm=baseline, bootstrap_reps=self.config.bootstrap_reps,
            seed=self.config.seed, output_dir=self.config.output_dir, arm_configs={arm.name: arm for arm in arms},
        )

    grade_predictions = grade_file
    compare = compare_prediction_files
