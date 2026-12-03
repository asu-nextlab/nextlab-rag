#!/usr/bin/env python3
"""Check training data for leakage against the current evaluation sets.

The check is deliberately strict about the two failure modes that invalidate a
benchmark: an exact question copied into training, and a gold evidence chunk
shared between training and evaluation. Gold document overlap is reported as a
warning because a document can support different facts, but it is still a risk
signal. Retrieved-note overlap is reported separately because a training row can
contain an eval document as a distractor even when that document is not its gold
evidence.

Run it directly, or let ``training/train_qlora.py`` call it before training.

Exit codes:
  0  no exact question or gold chunk overlap in active training
  1  leakage found, or quarantine/draft leakage when the matching flag is set
  2  configuration or input error

Drafts are scanned and reported as warnings by default because they are not
active training input. Use --include-drafts to make draft leakage a hard
failure before regenerating SFT data.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_FILES = [
    REPO_ROOT / "eval/questions.v3.jsonl",
    REPO_ROOT / "eval/fresh.v3.jsonl",
    REPO_ROOT / "eval/holdout.v4.jsonl",
]
DEFAULT_TRAIN_FILES = [
    REPO_ROOT / "training/data/gen_sft_train.jsonl",
    REPO_ROOT / "training/data/gen_sft_val.jsonl",
]
DEFAULT_QUARANTINE_DIR = REPO_ROOT / "training/data/quarantine"
DEFAULT_DRAFT_DIR = REPO_ROOT / "training/question-gen/drafts"
DEFAULT_REPORT = REPO_ROOT / "training/data/leakage-report.json"

QUESTION_RE = re.compile(r"Question:\s*(.*?)(?:\nAnswer in one sentence|\Z)", re.DOTALL)
TOKEN_RE = re.compile(r"[a-z0-9]+")


class LeakageError(Exception):
    """Bad input or configuration."""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise LeakageError(f"file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LeakageError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise LeakageError(f"{path}:{lineno}: expected a JSON object")
            rows.append(row)
    return rows


def extract_question(row: dict[str, Any]) -> str | None:
    """Return the question text from an eval row or a training chat row."""
    direct = row.get("question")
    if isinstance(direct, str) and direct.strip():
        return " ".join(direct.split())
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, str) or "Question:" not in content:
            continue
        match = QUESTION_RE.search(content)
        if match:
            question = " ".join(match.group(1).split())
            if question:
                return question
    return None


def normalize_question(text: str) -> str:
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def token_set(text: str) -> set[str]:
    return set(TOKEN_RE.findall(normalize_question(text)))


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def row_gold_chunks(row: dict[str, Any], eval_by_qid: dict[str, dict[str, Any]]) -> set[str]:
    """Gold evidence chunks for a training row.

    Generated SFT rows carry ``meta.gold_chunk_ids``. The older dev-derived rows
    do not, so their qid is resolved through the eval row with the same qid.
    """
    # Draft rows carry gold_chunk_ids at the top level; generated SFT rows
    # carry them under meta.
    for source in (row, row.get("meta")):
        if not isinstance(source, dict):
            continue
        gold = source.get("gold_chunk_ids")
        if isinstance(gold, list):
            return {str(chunk_id) for chunk_id in gold if chunk_id}
    qid = row.get("qid")
    if isinstance(qid, str) and qid in eval_by_qid:
        return {str(chunk_id) for chunk_id in (eval_by_qid[qid].get("gold_chunk_ids") or [])}
    return set()


def row_context_chunks(row: dict[str, Any]) -> set[str]:
    """Retrieved note chunks recorded in a training row, if any."""
    meta = row.get("meta")
    if not isinstance(meta, dict):
        return set()
    note_map = meta.get("note_map")
    if not isinstance(note_map, dict):
        return set()
    return {str(chunk_id) for chunk_id in note_map.values() if chunk_id}


def gold_docs(chunks: Iterable[str], row: dict[str, Any] | None = None) -> set[str]:
    docs = {str(chunk_id).split("-")[0] for chunk_id in chunks if chunk_id}
    if row is not None:
        for doc_id in row.get("gold_doc_ids") or []:
            if doc_id:
                docs.add(str(doc_id))
    return docs


def load_eval(path: Path) -> dict[str, Any]:
    rows = load_jsonl(path)
    by_qid: dict[str, dict[str, Any]] = {}
    records = []
    for row in rows:
        qid = row.get("qid")
        if not isinstance(qid, str) or not qid:
            raise LeakageError(f"{path}: eval row missing qid")
        if qid in by_qid:
            raise LeakageError(f"{path}: duplicate qid {qid}")
        by_qid[qid] = row
        question = extract_question(row)
        if not question:
            raise LeakageError(f"{path}:{qid}: missing question text")
        chunks = {str(chunk_id) for chunk_id in (row.get("gold_chunk_ids") or [])}
        records.append(
            {
                "qid": qid,
                "split": row.get("split"),
                "question": question,
                "normalized": normalize_question(question),
                "tokens": token_set(question),
                "gold_chunks": chunks,
                "gold_docs": gold_docs(chunks, row),
            }
        )
    return {
        "path": str(path),
        "rows": len(rows),
        "by_qid": by_qid,
        "records": records,
        "gold_chunks": {chunk for record in records for chunk in record["gold_chunks"]},
        "gold_docs": {doc for record in records for doc in record["gold_docs"]},
    }


def load_train(path: Path, eval_by_qid: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = load_jsonl(path)
    records = []
    for row in rows:
        qid = row.get("qid")
        if not isinstance(qid, str) or not qid:
            raise LeakageError(f"{path}: training row missing qid")
        question = extract_question(row)
        if not question:
            raise LeakageError(f"{path}:{qid}: missing question text")
        gold_chunks = row_gold_chunks(row, eval_by_qid)
        records.append(
            {
                "qid": qid,
                "question": question,
                "normalized": normalize_question(question),
                "tokens": token_set(question),
                "gold_chunks": gold_chunks,
                "gold_docs": gold_docs(gold_chunks, row),
                "context_chunks": row_context_chunks(row),
            }
        )
    return {
        "path": str(path),
        "rows": len(rows),
        "records": records,
        "gold_chunks": {chunk for record in records for chunk in record["gold_chunks"]},
        "gold_docs": {doc for record in records for doc in record["gold_docs"]},
        "context_chunks": {chunk for record in records for chunk in record["context_chunks"]},
    }


def compare(
    train: dict[str, Any],
    evals: list[dict[str, Any]],
    near_threshold: float,
) -> dict[str, Any]:
    exact: list[dict[str, Any]] = []
    chunk_hits: list[dict[str, Any]] = []
    doc_hits: list[dict[str, Any]] = []
    context_hits: list[dict[str, Any]] = []
    near: list[dict[str, Any]] = []

    for eval_set in evals:
        eval_name = Path(eval_set["path"]).name
        for train_record in train["records"]:
            for eval_record in eval_set["records"]:
                if train_record["normalized"] == eval_record["normalized"]:
                    exact.append(
                        {
                            "train_file": Path(train["path"]).name,
                            "train_qid": train_record["qid"],
                            "eval_file": eval_name,
                            "eval_qid": eval_record["qid"],
                            "question": train_record["question"],
                        }
                    )
                score = jaccard(train_record["tokens"], eval_record["tokens"])
                if score >= near_threshold:
                    near.append(
                        {
                            "train_file": Path(train["path"]).name,
                            "train_qid": train_record["qid"],
                            "eval_file": eval_name,
                            "eval_qid": eval_record["qid"],
                            "jaccard": round(score, 4),
                            "train_question": train_record["question"],
                            "eval_question": eval_record["question"],
                        }
                    )
                shared_chunks = train_record["gold_chunks"] & eval_record["gold_chunks"]
                for chunk_id in sorted(shared_chunks):
                    chunk_hits.append(
                        {
                            "train_file": Path(train["path"]).name,
                            "train_qid": train_record["qid"],
                            "eval_file": eval_name,
                            "eval_qid": eval_record["qid"],
                            "chunk_id": chunk_id,
                        }
                    )
                shared_docs = train_record["gold_docs"] & eval_record["gold_docs"]
                for doc_id in sorted(shared_docs):
                    doc_hits.append(
                        {
                            "train_file": Path(train["path"]).name,
                            "train_qid": train_record["qid"],
                            "eval_file": eval_name,
                            "eval_qid": eval_record["qid"],
                            "doc_id": doc_id,
                        }
                    )
                shared_context = train_record["context_chunks"] & eval_record["gold_chunks"]
                for chunk_id in sorted(shared_context):
                    context_hits.append(
                        {
                            "train_file": Path(train["path"]).name,
                            "train_qid": train_record["qid"],
                            "eval_file": eval_name,
                            "eval_qid": eval_record["qid"],
                            "chunk_id": chunk_id,
                        }
                    )

    near.sort(key=lambda item: item["jaccard"], reverse=True)
    return {
        "exact_question_overlaps": exact,
        "gold_chunk_overlaps": chunk_hits,
        "gold_doc_overlaps": doc_hits,
        "context_chunk_overlaps": context_hits,
        "near_duplicates": near[:500],
        "near_duplicate_total": len(near),
    }


def eval_cross_duplicates(evals: list[dict[str, Any]], near_threshold: float) -> dict[str, Any]:
    exact: list[dict[str, Any]] = []
    near: list[dict[str, Any]] = []
    for left_index, left in enumerate(evals):
        for right in evals[left_index + 1 :]:
            left_name = Path(left["path"]).name
            right_name = Path(right["path"]).name
            for left_record in left["records"]:
                for right_record in right["records"]:
                    if left_record["normalized"] == right_record["normalized"]:
                        exact.append(
                            {
                                "left_file": left_name,
                                "left_qid": left_record["qid"],
                                "right_file": right_name,
                                "right_qid": right_record["qid"],
                                "question": left_record["question"],
                            }
                        )
                    score = jaccard(left_record["tokens"], right_record["tokens"])
                    if score >= near_threshold:
                        near.append(
                            {
                                "left_file": left_name,
                                "left_qid": left_record["qid"],
                                "right_file": right_name,
                                "right_qid": right_record["qid"],
                                "jaccard": round(score, 4),
                                "left_question": left_record["question"],
                                "right_question": right_record["question"],
                            }
                        )
    near.sort(key=lambda item: item["jaccard"], reverse=True)
    return {
        "exact_question_duplicates": exact,
        "near_duplicates": near[:500],
        "near_duplicate_total": len(near),
    }


def summarize(comparison: dict[str, Any]) -> dict[str, Any]:
    return {
        "exact_question_overlaps": len(comparison["exact_question_overlaps"]),
        "gold_chunk_overlaps": len(comparison["gold_chunk_overlaps"]),
        "gold_doc_overlaps": len(comparison["gold_doc_overlaps"]),
        "context_chunk_overlaps": len(comparison["context_chunk_overlaps"]),
        "near_duplicates": comparison["near_duplicate_total"],
    }


def summarize_by_eval(comparison: dict[str, Any], eval_names: list[str]) -> dict[str, dict[str, int]]:
    """Count each overlap type per eval file, including zero rows."""
    result = {
        name: {
            "exact_question_overlaps": 0,
            "gold_chunk_overlaps": 0,
            "gold_doc_overlaps": 0,
            "context_chunk_overlaps": 0,
            "near_duplicates": 0,
        }
        for name in eval_names
    }
    for key in (
        "exact_question_overlaps",
        "gold_chunk_overlaps",
        "gold_doc_overlaps",
        "context_chunk_overlaps",
    ):
        for item in comparison[key]:
            name = item.get("eval_file")
            if name in result:
                result[name][key] += 1
    for item in comparison["near_duplicates"]:
        name = item.get("eval_file")
        if name in result:
            result[name]["near_duplicates"] += 1
    return result


def discover_quarantine(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(path for path in directory.glob("*.jsonl") if path.is_file())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-file",
        action="append",
        type=Path,
        dest="eval_files",
        help="eval JSONL file (repeatable); defaults to questions.v3, fresh.v3, and holdout.v4, all required",
    )
    parser.add_argument(
        "--train-file",
        action="append",
        type=Path,
        dest="train_files",
        help="active training JSONL file (repeatable); defaults to gen_sft_train and gen_sft_val",
    )
    parser.add_argument(
        "--quarantine-dir",
        type=Path,
        default=DEFAULT_QUARANTINE_DIR,
        help="directory of quarantined JSONL files to report separately",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
        help="path for the JSON report",
    )
    parser.add_argument(
        "--near-threshold",
        type=float,
        default=0.7,
        help="token Jaccard threshold for near-duplicate reporting (default 0.7)",
    )
    parser.add_argument(
        "--include-quarantine",
        action="store_true",
        help="fail on quarantine overlap too (for audit runs)",
    )
    parser.add_argument(
        "--include-drafts",
        action="store_true",
        help="fail on draft exact-question or gold-chunk overlap too (for audit runs)",
    )
    parser.add_argument("--quiet", action="store_true", help="do not print the summary")
    args = parser.parse_args(argv)

    eval_paths = args.eval_files or DEFAULT_EVAL_FILES
    missing = [str(path) for path in eval_paths if not path.exists()]
    if missing:
        raise LeakageError("required eval file missing: " + ", ".join(missing))
    train_paths = args.train_files or [path for path in DEFAULT_TRAIN_FILES if path.exists()]
    if not train_paths:
        raise LeakageError("no active training files found")

    evals = [load_eval(path) for path in eval_paths]
    eval_by_qid: dict[str, dict[str, Any]] = {}
    for eval_set in evals:
        eval_by_qid.update(eval_set["by_qid"])

    trains = [load_train(path, eval_by_qid) for path in train_paths]
    active_comparison = {
        "exact_question_overlaps": [],
        "gold_chunk_overlaps": [],
        "gold_doc_overlaps": [],
        "context_chunk_overlaps": [],
        "near_duplicates": [],
        "near_duplicate_total": 0,
    }
    for train in trains:
        comparison = compare(train, evals, args.near_threshold)
        for key in (
            "exact_question_overlaps",
            "gold_chunk_overlaps",
            "gold_doc_overlaps",
            "context_chunk_overlaps",
            "near_duplicates",
        ):
            active_comparison[key].extend(comparison[key])
        active_comparison["near_duplicate_total"] += comparison["near_duplicate_total"]
    active_comparison["near_duplicates"].sort(key=lambda item: item["jaccard"], reverse=True)
    active_comparison["near_duplicates"] = active_comparison["near_duplicates"][:500]

    quarantine_paths = discover_quarantine(args.quarantine_dir)
    quarantine_comparison = {
        "exact_question_overlaps": [],
        "gold_chunk_overlaps": [],
        "gold_doc_overlaps": [],
        "context_chunk_overlaps": [],
        "near_duplicates": [],
        "near_duplicate_total": 0,
    }
    for path in quarantine_paths:
        quarantine = load_train(path, eval_by_qid)
        comparison = compare(quarantine, evals, args.near_threshold)
        for key in (
            "exact_question_overlaps",
            "gold_chunk_overlaps",
            "gold_doc_overlaps",
            "context_chunk_overlaps",
            "near_duplicates",
        ):
            quarantine_comparison[key].extend(comparison[key])
        quarantine_comparison["near_duplicate_total"] += comparison["near_duplicate_total"]
    quarantine_comparison["near_duplicates"].sort(key=lambda item: item["jaccard"], reverse=True)
    quarantine_comparison["near_duplicates"] = quarantine_comparison["near_duplicates"][:500]

    drafts: list[dict[str, Any]] = []
    draft_comparison = {
        "exact_question_overlaps": [],
        "gold_chunk_overlaps": [],
        "gold_doc_overlaps": [],
        "context_chunk_overlaps": [],
        "near_duplicates": [],
        "near_duplicate_total": 0,
    }
    for path in sorted(DEFAULT_DRAFT_DIR.glob("*.jsonl")):
        draft = load_train(path, eval_by_qid)
        drafts.append(draft)
        comparison = compare(draft, evals, args.near_threshold)
        for key in (
            "exact_question_overlaps",
            "gold_chunk_overlaps",
            "gold_doc_overlaps",
            "context_chunk_overlaps",
            "near_duplicates",
        ):
            draft_comparison[key].extend(comparison[key])
        draft_comparison["near_duplicate_total"] += comparison["near_duplicate_total"]
    draft_comparison["near_duplicates"].sort(key=lambda item: item["jaccard"], reverse=True)
    draft_comparison["near_duplicates"] = draft_comparison["near_duplicates"][:500]

    cross = eval_cross_duplicates(evals, args.near_threshold)
    active_summary = summarize(active_comparison)
    quarantine_summary = summarize(quarantine_comparison)
    draft_summary = summarize(draft_comparison)
    eval_names = [Path(eval_set["path"]).name for eval_set in evals]
    active_by_eval = summarize_by_eval(active_comparison, eval_names)
    quarantine_by_eval = summarize_by_eval(quarantine_comparison, eval_names)
    active_fail = bool(active_summary["exact_question_overlaps"] or active_summary["gold_chunk_overlaps"])
    quarantine_fail = bool(
        quarantine_summary["exact_question_overlaps"] or quarantine_summary["gold_chunk_overlaps"]
    )
    drafts_fail = bool(
        draft_summary["exact_question_overlaps"] or draft_summary["gold_chunk_overlaps"]
    )
    failed = active_fail or (args.include_quarantine and quarantine_fail) or (
        args.include_drafts and drafts_fail
    )

    report = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "near_threshold": args.near_threshold,
        "eval_files": [
            {
                "path": eval_set["path"],
                "rows": eval_set["rows"],
                "gold_chunks": len(eval_set["gold_chunks"]),
                "gold_docs": len(eval_set["gold_docs"]),
            }
            for eval_set in evals
        ],
        "train_files": [
            {
                "path": train["path"],
                "rows": train["rows"],
                "gold_chunks": len(train["gold_chunks"]),
                "gold_docs": len(train["gold_docs"]),
                "context_chunks": len(train["context_chunks"]),
            }
            for train in trains
        ],
        "quarantine_files": [
            {"path": str(path), "rows": len(load_jsonl(path))} for path in quarantine_paths
        ],
        "draft_files": [
            {
                "path": draft["path"],
                "rows": draft["rows"],
                "gold_chunks": len(draft["gold_chunks"]),
                "gold_docs": len(draft["gold_docs"]),
            }
            for draft in drafts
        ],
        "summary": {
            "active": active_summary,
            "active_by_eval": active_by_eval,
            "quarantine": quarantine_summary,
            "quarantine_by_eval": quarantine_by_eval,
            "drafts": draft_summary,
            "eval_cross_duplicates": {
                "exact_question_duplicates": len(cross["exact_question_duplicates"]),
                "near_duplicates": cross["near_duplicate_total"],
            },
            "fail": failed,
            "active_fail": active_fail,
            "quarantine_fail": quarantine_fail,
            "drafts_fail": drafts_fail,
            "include_quarantine": args.include_quarantine,
            "include_drafts": args.include_drafts,
        },
        "active": active_comparison,
        "quarantine": quarantine_comparison,
        "drafts": draft_comparison,
        "eval_cross_duplicates": cross,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.quiet:
        print(f"report: {args.report}")
        print(
            "active: exact_questions={exact_question_overlaps} gold_chunks={gold_chunk_overlaps} "
            "gold_docs={gold_doc_overlaps} context_chunks={context_chunk_overlaps} "
            "near_duplicates={near_duplicates}".format(**active_summary)
        )
        print(
            "quarantine: exact_questions={exact_question_overlaps} gold_chunks={gold_chunk_overlaps} "
            "gold_docs={gold_doc_overlaps} context_chunks={context_chunk_overlaps} "
            "near_duplicates={near_duplicates}".format(**quarantine_summary)
        )
        print(
            "drafts: exact_questions={exact_question_overlaps} gold_chunks={gold_chunk_overlaps} "
            "gold_docs={gold_doc_overlaps} near_duplicates={near_duplicates}".format(**draft_summary)
        )
        print(
            "eval cross-file: exact_questions={exact_question_duplicates} near_duplicates={near_duplicates}".format(
                **report["summary"]["eval_cross_duplicates"]
            )
        )
        if active_fail:
            print("FAIL: active training data has exact question or gold chunk overlap", file=sys.stderr)
        if quarantine_fail and args.include_quarantine:
            print("FAIL: quarantined data has exact question or gold chunk overlap", file=sys.stderr)
        if drafts_fail:
            stream = sys.stderr if args.include_drafts else sys.stdout
            print(
                "WARNING: draft data has exact question or gold chunk overlap "
                "(not active training; pass --include-drafts to fail)",
                file=stream,
            )
        if not failed:
            print("PASS: no active exact question or gold chunk overlap")

    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LeakageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
