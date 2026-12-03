from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "eval"


@pytest.fixture()
def answer_eval(monkeypatch):
    monkeypatch.delenv("NEXTLAB_QUESTIONS", raising=False)
    spec = importlib.util.spec_from_file_location(
        "answer_eval_for_split_test", EVAL_DIR / "answer_eval.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("split", "filename", "row_split"),
    (
        ("fresh", "fresh.v3.jsonl", "fresh"),
        ("holdout", "holdout.v4.jsonl", "test"),
    ),
)
def test_load_questions_uses_split_file(answer_eval, split, filename, row_split) -> None:
    if not answer_eval.question_file(split).exists():
        pytest.skip(f"{filename} is not present")
    assert answer_eval.question_file(split).name == filename
    rows = answer_eval.load_questions(split)
    assert rows
    assert {row["split"] for row in rows} == {row_split}


def test_check_prepared_refuses_other_question_hash(answer_eval, tmp_path: Path) -> None:
    if not answer_eval.question_file("dev").exists():
        pytest.skip("questions.v3.jsonl is not present")
    path = tmp_path / "prepared.json"
    path.write_text(json.dumps({"question_hash": "0" * 64, "split": "dev", "items": {}}))
    with pytest.raises(RuntimeError, match="different question file"):
        answer_eval.check_prepared({"question_hash": "0" * 64, "split": "dev", "items": {}}, path)


def test_check_prepared_accepts_matching_hash(answer_eval, tmp_path: Path) -> None:
    if not answer_eval.question_file("dev").exists():
        pytest.skip("questions.v3.jsonl is not present")
    meta = {
        "question_hash": answer_eval.question_hash(answer_eval.question_file("dev")),
        "split": "dev",
        "items": {},
    }
    answer_eval.check_prepared(meta, tmp_path / "prepared.json")


@pytest.mark.parametrize(
    "payload",
    (
        {"q1": {"qid": "q1"}},
        {"questions": "questions.v3.jsonl", "split": "dev", "items": {}},
    ),
)
def test_check_prepared_refuses_legacy_without_hash(answer_eval, tmp_path: Path, payload) -> None:
    path = tmp_path / "prepared.json"
    with pytest.raises(RuntimeError, match="no question hash"):
        answer_eval.check_prepared(payload, path)


@pytest.mark.parametrize(
    "payload",
    (
        {"q1": {"qid": "q1"}},
        {"questions": "questions.v3.jsonl", "split": "dev", "items": {}},
    ),
)
def test_check_prepared_allows_legacy_with_flag(answer_eval, monkeypatch, tmp_path: Path, payload) -> None:
    monkeypatch.setattr(answer_eval, "ALLOW_LEGACY", True)
    answer_eval.check_prepared(payload, tmp_path / "prepared.json")
