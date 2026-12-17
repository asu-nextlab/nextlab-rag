"""Verify the training workflow without downloading models or using a GPU."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from nextlab.config import read_jsonl, sha256_file, write_json, write_jsonl
from nextlab.training import (
    DatasetPrepConfig,
    LeakageError,
    TrainingConfig,
    TrainingPipeline,
    assemble_sft_dataset,
    check_leakage,
    export_model,
)
from nextlab.training.cli import main

ROOT = Path(__file__).resolve().parents[1]


def _sft_row(qid, question, *chunks):
    return {
        "qid": qid,
        "question": question,
        "gold_chunk_ids": list(chunks),
        "messages": [{"role": "user", "content": f"Question: {question}"}],
        "completion": "A verified answer [S1].",
    }


@pytest.fixture
def inputs(tmp_path):
    train, val, evaluation = (tmp_path / name for name in ("train.jsonl", "val.jsonl", "eval.jsonl"))
    write_jsonl(train, [_sft_row("t1", "Who ran the pilot?", "pilot-01")])
    write_jsonl(val, [_sft_row("v1", "Where are the workshops held?", "workshops-01")])
    write_jsonl(evaluation, [{"qid": "e1", "question": "Which lab hosted the talks?", "gold_chunk_ids": ["talks-01"]}])
    return train, val, evaluation


@pytest.mark.parametrize("layout", ["items", "flat", "jsonl"])
def test_prepare_keeps_transitive_evidence_in_one_split(tmp_path, layout):
    def prepared(qid, gold, *, sources=None, answerable=True):
        return {
            "qid": qid,
            "question": f"What does {qid} describe?",
            "answer": "The project.",
            "answerable": answerable,
            "gold_chunk_ids": gold,
            "sources": [
                {"id": f"S{index}", "chunk_id": chunk, "passage_text": "A project detail."}
                for index, chunk in enumerate(gold if sources is None else sources, start=1)
            ],
        }

    rows = [
        prepared("a", ["c1", "c2"]),
        prepared("b", ["c2", "c3"]),
        prepared("c", ["c3", "c4"]),
        prepared("d", ["c5"]),
        prepared("no-answer", [], answerable=False),
        prepared("unsupported", ["c6", "c7"], sources=["c6"]),
    ]
    source = tmp_path / ("prepared.jsonl" if layout == "jsonl" else "prepared.json")
    if layout == "jsonl":
        write_jsonl(source, rows)
    else:
        items = {row["qid"]: row for row in rows}
        write_json(source, {"items": items} if layout == "items" else items)
    manifest = assemble_sft_dataset(DatasetPrepConfig(source, tmp_path, val_fraction=0.4))
    train = read_jsonl(tmp_path / "sft_train.jsonl")
    val = read_jsonl(tmp_path / "sft_val.jsonl")
    splits = [{row["qid"] for row in split} for split in (train, val)]
    assert any({"a", "b", "c"} <= split for split in splits)
    assert "no-answer" in splits[1]
    assert not ({chunk for row in train for chunk in row["gold_chunk_ids"]}
                & {chunk for row in val for chunk in row["gold_chunk_ids"]})
    actual = {row["qid"]: row for row in train + val}
    assert actual["a"]["question"] == rows[0]["question"]
    assert actual["a"]["answerable"] is True
    assert actual["a"]["gold_chunk_ids"] == ["c1", "c2"]
    assert actual["a"]["completion"] == "The project [S1][S2]."
    assert actual["no-answer"]["completion"] == "NOT FOUND"
    assert manifest["dropped"]["gold_evidence_not_fully_selected"] == 1
    assert manifest["component_count"] == 3
    assert manifest["counts"]["val"] == len(val)
    assert manifest["sha256"]["sft_train.jsonl"] == sha256_file(tmp_path / "sft_train.jsonl")


def test_check_leakage_passes_clean_inputs(inputs, tmp_path):
    train, val, evaluation = inputs
    report_path = tmp_path / "reports" / "leakage.json"
    result = check_leakage([train, val], [evaluation], report_path=report_path)
    assert result.passed
    assert result.train_files == [str(train), str(val)]
    assert result.eval_files == [str(evaluation)]
    assert result.report_path == str(report_path)
    assert json.loads(report_path.read_text())["passed"] is True


@pytest.mark.parametrize(
    ("row", "passed", "overlap_field"),
    [
        ({"question": " WHO ran the pilot?! "}, False, "exact_question_overlaps"),
        ({"question": "What changed?", "meta": {"gold_chunk_ids": ["pilot-01"]}}, False, "gold_chunk_overlaps"),
        ({"question": "What changed?", "evidence": [{"chunk_id": "pilot-01"}]}, False, "gold_chunk_overlaps"),
        ({"question": "What changed?", "gold_chunk_ids": ["pilot-02"]}, True, "gold_doc_overlaps"),
        ({"question": "Who ran the pilot program?"}, True, "near_duplicates"),
    ],
)
def test_check_leakage_reports_blocking_and_warning_overlaps(inputs, row, passed, overlap_field):
    train, val, evaluation = inputs
    write_jsonl(evaluation, [dict(row, qid="e1")])
    report = check_leakage([train, val], [evaluation])
    assert report.passed is passed
    assert getattr(report, overlap_field)


def test_check_leakage_requires_all_default_eval_files(inputs, tmp_path):
    train, val, evaluation = inputs
    with pytest.raises(LeakageError, match="required eval file missing"):
        check_leakage([train, val], [evaluation, tmp_path / "missing.jsonl"])

    write_jsonl(tmp_path / "eval/questions.v3.jsonl", read_jsonl(evaluation))
    config = TrainingConfig(train_file=train, val_file=val, run_dir=tmp_path / "run")
    with pytest.raises(LeakageError, match=r"required eval file missing.*holdout.v4.jsonl"):
        TrainingPipeline(config, repo_root=tmp_path).run(dry_run=True)


@pytest.mark.parametrize("method", ["lora", "qlora", "full_bf16"])
def test_dry_run_for_each_training_method(inputs, tmp_path, monkeypatch, method):
    train, val, evaluation = inputs
    second_eval = tmp_path / "second-eval.jsonl"
    write_jsonl(second_eval, [{"qid": "e2", "question": "When did the lab open?"}])

    def unexpected_run(*args, **kwargs):
        pytest.fail(f"Dry run launched a subprocess: {args!r}")

    monkeypatch.setattr(subprocess, "run", unexpected_run)
    run_dir = tmp_path / "test run"
    config = TrainingConfig(
        method=method, train_file=train, val_file=val,
        eval_files=[evaluation, second_eval], run_dir=run_dir, model_revision="test-revision",
        epochs=3, lr=3e-5, grad_accum=5, lora_r=8, max_len=1536, seed=17,
        skip_generation_check=True,
    )
    manifest = TrainingPipeline(config).run(dry_run=True)
    assert manifest == json.loads((run_dir / "run-manifest.json").read_text())
    assert manifest["leakage_report"]["passed"] is True
    assert Path(manifest["leakage_report"]["path"]).is_file()
    assert manifest["input_sha256"][str(evaluation)] == sha256_file(evaluation)
    command = manifest["command"]
    for flag, value in (
        ("--method", method), ("--model", config.model_id), ("--model-revision", config.model_revision),
        ("--train-file", str(train)), ("--val-file", str(val)), ("--run-dir", str(run_dir)),
        ("--epochs", "3"), ("--lr", "3e-05"), ("--grad-accum", "5"), ("--lora-r", "8"),
        ("--max-len", "1536"), ("--seed", "17"), ("--leakage-report", str(run_dir / "leakage-report.json")),
    ):
        assert command[command.index(flag) + 1] == value
    assert [command[i + 1] for i, flag in enumerate(command) if flag == "--eval-file"] == [
        str(evaluation), str(second_eval)
    ]
    assert "--skip-generation-check" in command


def test_legacy_dry_run_checks_eval_files_without_torch(inputs, tmp_path):
    train, val, evaluation = inputs
    command = [
        sys.executable, "-S", str(ROOT / "training/train_qlora.py"), "--dry-run",
        "--method", "full_bf16", "--train-file", str(train), "--val-file", str(val),
        "--eval-file", str(evaluation),
    ]
    run_dir = tmp_path / "clean"
    clean = subprocess.run([*command, "--run-dir", str(run_dir)], capture_output=True, text=True)
    assert clean.returncode == 0, clean.stderr
    manifest = json.loads((run_dir / "run-manifest.json").read_text())
    assert manifest["method"] == "full_bf16"
    assert manifest["train_examples"] == 1
    assert manifest["input_sha256"][str(train)] == sha256_file(train)
    assert Path(manifest["leakage_report"]) == run_dir / "leakage-report.json"

    leak = tmp_path / "leaked-eval.jsonl"
    write_jsonl(leak, [{"qid": "leak", "question": "Who ran the pilot?"}])
    run_dir = tmp_path / "blocked"
    blocked = subprocess.run(
        [*command, "--eval-file", str(leak), "--run-dir", str(run_dir)], capture_output=True, text=True
    )
    assert blocked.returncode != 0
    assert "training leakage check failed" in blocked.stderr
    assert (run_dir / "leakage-report.json").is_file()
    assert not (run_dir / "run-manifest.json").exists()

    custom_report = tmp_path / "custom" / "chosen-report.json"
    custom = subprocess.run(
        [*command, "--run-dir", str(tmp_path / "custom-run"), "--leakage-report", str(custom_report)],
        capture_output=True,
        text=True,
    )
    assert custom.returncode == 0, custom.stderr
    assert custom_report.is_file()


def test_leakage_rejects_empty_eval_file(inputs, tmp_path):
    train, _, _ = inputs
    empty_eval = tmp_path / "empty-eval.jsonl"
    empty_eval.write_text("", encoding="utf-8")
    with pytest.raises(LeakageError, match="empty"):
        check_leakage([train], [empty_eval])


def test_export_hf_merged_copies_full_checkpoint(tmp_path):
    ckpt = tmp_path / "full-ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type": "qwen2"}\n', encoding="utf-8")
    (ckpt / "model.safetensors").write_text("weights", encoding="utf-8")
    out = tmp_path / "exported"
    result = export_model(ckpt, out, export_format="hf-merged")
    assert (out / "model.safetensors").is_file()
    assert json.loads(result.manifest_path.read_text(encoding="utf-8"))["model_dir"] == str(out.resolve())


def test_cli_resolves_config_environment_and_flags(inputs, monkeypatch, tmp_path, capsys):
    train, val, evaluation = inputs
    config_path = tmp_path / "train.json"
    write_json(config_path, {
        "train_file": str(train), "val_file": str(val), "eval_files": [str(evaluation)],
        "method": "qlora", "epochs": 7,
        "run_dir": str(tmp_path / "run"),
    })
    monkeypatch.setenv("NEXTLAB_TRAIN_METHOD", "lora")
    monkeypatch.setenv("NEXTLAB_TRAIN_EPOCHS", "3")
    result = main(["run", "--config", str(config_path), "--dry-run", "--method", "full_bf16"])
    assert result == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["config"]["epochs"] == 3
    assert manifest["method"] == "full_bf16"


@pytest.mark.parametrize(
    ("kind", "files"),
    [
        ("full", ("config.json", "model.safetensors")),
        ("lora", ("adapter_config.json", "adapter_model.safetensors")),
    ],
)
def test_export_gguf_plan_for_full_and_adapter_checkpoints(tmp_path, kind, files):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for name in files:
        (checkpoint / name).touch()
    result = export_model(checkpoint, tmp_path / "export with spaces")
    manifest = json.loads(result.manifest_path.read_text())
    assert result.checkpoint_kind == manifest["checkpoint_kind"] == kind
    assert manifest["quant"] == "Q8_0"
    assert "convert_hf_to_gguf.py" in manifest["convert_command"]
    assert "llama-quantize" in manifest["quantize_command"]
    assert shlex.split(manifest["serve_command"])[0] == f"NEXTLAB_GGUF_PATH={manifest['gguf_path']}"
    if kind == "lora":
        assert "--format hf-merged" in manifest["merge_command"]
    else:
        assert str(checkpoint) in manifest["convert_command"]


def test_export_rejects_invalid_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="no Full-FT or LoRA chat model found"):
        export_model(tmp_path, tmp_path / "export")


def test_bare_leakage_report_flag_writes_to_run_dir_outside_dry_run(inputs, tmp_path):
    train, val, _ = inputs
    leak = tmp_path / "leaked-eval.jsonl"
    write_jsonl(leak, [{"qid": "leak", "question": "Who ran the pilot?"}])
    run_dir = tmp_path / "real-run"
    result = subprocess.run(
        [
            sys.executable, "-S", str(ROOT / "training/train_qlora.py"),
            "--train-file", str(train), "--val-file", str(val),
            "--eval-file", str(leak), "--run-dir", str(run_dir),
            "--leakage-report",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert (run_dir / "leakage-report.json").is_file()
    assert str(run_dir / "leakage-report.json") in result.stderr
