"""The leakage checker must require every default eval file."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKER_PATH = REPO_ROOT / "training/check_training_leakage.py"


def load_checker():
    spec = importlib.util.spec_from_file_location("check_training_leakage", CHECKER_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_eval_files_name_all_three_current_sets():
    checker = load_checker()
    assert [path.name for path in checker.DEFAULT_EVAL_FILES] == [
        "questions.v3.jsonl",
        "fresh.v3.jsonl",
        "holdout.v4.jsonl",
    ]


def test_missing_default_eval_file_raises(monkeypatch, tmp_path):
    checker = load_checker()
    missing = tmp_path / "holdout.v4.jsonl"
    monkeypatch.setattr(
        checker,
        "DEFAULT_EVAL_FILES",
        [
            REPO_ROOT / "eval/questions.v3.jsonl",
            REPO_ROOT / "eval/fresh.v3.jsonl",
            missing,
        ],
    )
    with pytest.raises(checker.LeakageError, match="required eval file missing.*holdout.v4.jsonl"):
        checker.main(["--quiet", "--report", str(tmp_path / "report.json")])


def test_missing_default_eval_file_exits_2(tmp_path):
    checker_copy = tmp_path / "training/check_training_leakage.py"
    checker_copy.parent.mkdir()
    checker_copy.write_text(CHECKER_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "questions.v3.jsonl").write_text("{}\n", encoding="utf-8")
    (eval_dir / "fresh.v3.jsonl").write_text("{}\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(checker_copy), "--quiet"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "required eval file missing" in result.stderr
    assert "holdout.v4.jsonl" in result.stderr


def test_row_gold_chunks_reads_top_level_draft_field():
    checker = load_checker()
    row = {"qid": "gA-026", "gold_chunk_ids": ["doc-001-000"], "meta": {}}
    assert checker.row_gold_chunks(row, {}) == {"doc-001-000"}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_draft_gold_chunk_overlap_is_reported_but_warns_by_default(monkeypatch, tmp_path):
    checker = load_checker()
    chunk = "docA-001-000"
    write_jsonl(
        tmp_path / "eval.jsonl",
        [
            {
                "qid": "eval-1",
                "question": "What did the pilot report?",
                "split": "test",
                "gold_chunk_ids": [chunk],
                "gold_doc_ids": ["docA"],
            }
        ],
    )
    write_jsonl(
        tmp_path / "train.jsonl",
        [
            {
                "qid": "train-1",
                "question": "Which partner joined the pilot?",
                "gold_chunk_ids": ["docB-001-000"],
            }
        ],
    )
    write_jsonl(
        tmp_path / "drafts/drafts-A.jsonl",
        [
            {
                "qid": "gA-026",
                "question": "What did the pilot report?",
                "gold_chunk_ids": [chunk],
                "gold_doc_ids": ["docA"],
            }
        ],
    )
    monkeypatch.setattr(checker, "DEFAULT_DRAFT_DIR", tmp_path / "drafts")

    base_args = [
        "--eval-file",
        str(tmp_path / "eval.jsonl"),
        "--train-file",
        str(tmp_path / "train.jsonl"),
        "--quarantine-dir",
        str(tmp_path / "quarantine"),
        "--report",
        str(tmp_path / "report.json"),
        "--quiet",
    ]
    assert checker.main(base_args) == 0
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    drafts = report["summary"]["drafts"]
    assert drafts["exact_question_overlaps"] == 1
    assert drafts["gold_chunk_overlaps"] == 1
    assert drafts["gold_doc_overlaps"] == 1
    assert report["summary"]["drafts_fail"] is True
    assert report["summary"]["fail"] is False

    assert checker.main(base_args + ["--include-drafts"]) == 1


def test_current_drafts_catch_known_holdout_gold_chunk_overlaps():
    checker = load_checker()
    draft_dir = REPO_ROOT / "training/question-gen/drafts"
    if not draft_dir.exists():
        pytest.skip("drafts are not present")

    holdout = checker.load_eval(REPO_ROOT / "eval/holdout.v4.jsonl")
    hold_by_qid = {record["qid"]: record for record in holdout["records"]}
    drafts: dict[str, dict] = {}
    for path in sorted(draft_dir.glob("*.jsonl")):
        for record in checker.load_train(path, {})["records"]:
            drafts[record["qid"]] = record

    for draft_qid, hold_qid, chunk_id in (
        ("gA-026", "hold-004", "21e8464e03e9f4b4eee8-000-000"),
        ("gB-005", "hold-012", "eb28c5d2c8f7cfc51559-000-000"),
        ("gC-029", "hold-017", "e924ca99bffb5015527b-000-000"),
    ):
        assert chunk_id in drafts[draft_qid]["gold_chunks"]
        assert chunk_id in hold_by_qid[hold_qid]["gold_chunks"]
