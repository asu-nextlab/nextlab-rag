"""Check training rows against required evaluation sets."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from nextlab.config import read_jsonl, write_json

DEFAULT_EVAL_FILES = (
    "eval/questions.v3.jsonl",
    "eval/fresh.v3.jsonl",
    "eval/holdout.v4.jsonl",
)
_QUESTION_RE = re.compile(
    r"Question:\s*(.*?)(?:\nAnswer in one sentence|\nWrite only the final sentence|"
    r"\n\nAnswer naturally|\Z)",
    re.DOTALL,
)


class LeakageError(ValueError):
    pass


@dataclass
class LeakageReport:
    passed: bool
    train_files: list[str]
    eval_files: list[str]
    exact_question_overlaps: list[dict]
    gold_chunk_overlaps: list[dict]
    gold_doc_overlaps: list[dict]
    report_path: str | None
    near_duplicates: list[dict] = field(default_factory=list)
    near_duplicate_total: int = 0


def _question(row: dict[str, Any]) -> str:
    direct = row.get("question")
    if isinstance(direct, str) and direct.strip():
        return " ".join(direct.split())
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, str) and (match := _QUESTION_RE.search(content)):
                return " ".join(match[1].split())
    return ""


def _ids(items: Any) -> set[str]:
    if not isinstance(items, list):
        return set()
    return {str(item) for item in items if isinstance(item, (str, int)) and item}


def _gold_chunks(row: dict[str, Any]) -> set[str] | None:
    meta = row.get("meta")
    for source in (row, meta):
        if isinstance(source, dict) and isinstance(source.get("gold_chunk_ids"), list):
            return _ids(source["gold_chunk_ids"])
    evidence = row.get("evidence")
    if isinstance(evidence, dict):
        evidence = evidence.get("gold_chunk_ids", evidence.get("chunk_ids", [evidence]))
    if isinstance(evidence, list) and evidence:
        # Older abstention rows store ["NOT_FOUND", qid] instead of chunk IDs.
        if evidence[0] in ("NOT_FOUND", "NO_GOLD"):
            return set()
        return _ids([item.get("chunk_id") if isinstance(item, dict) else item for item in evidence])
    return None


@dataclass
class _Record:
    file: Path
    qid: str
    question: str
    normalized: str
    tokens: set[str]
    chunks: set[str] | None
    docs: set[str]


def _load_records(paths: list[Path], *, evaluation: bool) -> list[_Record]:
    records = []
    for path in paths:
        seen = set()
        try:
            rows = read_jsonl(path)
        except (OSError, ValueError) as exc:
            raise LeakageError(str(exc)) from exc
        if evaluation and not rows:
            raise LeakageError(f"{path}: evaluation file is empty")

        for row in rows:
            qid = row.get("qid")
            if not isinstance(qid, str) or not qid:
                raise LeakageError(f"{path}: {'eval' if evaluation else 'training'} row missing qid")
            if evaluation and qid in seen:
                raise LeakageError(f"{path}: duplicate qid {qid}")
            seen.add(qid)
            question = _question(row)
            if not question:
                raise LeakageError(f"{path}:{qid}: missing question text")
            normalized = " ".join(re.findall(r"[a-z0-9]+", question.lower()))
            chunks = _gold_chunks(row)
            docs = _ids(row.get("gold_doc_ids"))
            if isinstance(row.get("meta"), dict):
                docs.update(_ids(row["meta"].get("gold_doc_ids")))
            records.append(_Record(path, qid, question, normalized, set(normalized.split()), chunks, docs))
    return records


def check_leakage(
    train_files: Iterable[Path | str],
    eval_files: Iterable[Path | str],
    *,
    report_path: Path | str | None = None,
) -> LeakageReport:
    train_paths = [Path(path) for path in train_files]
    eval_paths = [Path(path) for path in eval_files]
    if not eval_paths:
        raise LeakageError("no evaluation files configured")
    missing = [str(path) for path in eval_paths if not path.is_file()]
    if missing:
        raise LeakageError("required eval file missing: " + ", ".join(missing))
    if not train_paths:
        raise LeakageError("no active training files configured")

    evals = _load_records(eval_paths, evaluation=True)
    trains = _load_records(train_paths, evaluation=False)
    eval_chunks_by_qid = {}
    for evaluation in evals:
        eval_chunks_by_qid.setdefault(evaluation.qid, set()).update(evaluation.chunks or ())
        evaluation.docs.update(chunk.split("-")[0] for chunk in evaluation.chunks or ())

    report = LeakageReport(
        passed=True,
        train_files=[str(path) for path in train_paths],
        eval_files=[str(path) for path in eval_paths],
        exact_question_overlaps=[],
        gold_chunk_overlaps=[],
        gold_doc_overlaps=[],
        report_path=str(report_path) if report_path is not None else None,
    )
    for train in trains:
        # Older training rows may carry only the benchmark question ID.
        chunks = train.chunks if train.chunks is not None else eval_chunks_by_qid.get(train.qid, set())
        docs = train.docs | {chunk.split("-")[0] for chunk in chunks}
        for evaluation in evals:
            match = {
                "train_file": train.file.name,
                "train_qid": train.qid,
                "eval_file": evaluation.file.name,
                "eval_qid": evaluation.qid,
            }
            if train.normalized == evaluation.normalized:
                report.exact_question_overlaps.append(dict(match, question=train.question))
            for chunk in sorted(chunks & (evaluation.chunks or set())):
                report.gold_chunk_overlaps.append(dict(match, chunk_id=chunk))
            for doc in sorted(docs & evaluation.docs):
                report.gold_doc_overlaps.append(dict(match, doc_id=doc))

            shared_tokens = train.tokens & evaluation.tokens
            similarity = len(shared_tokens) / len(train.tokens | evaluation.tokens) if shared_tokens else 0
            if similarity >= 0.7:
                report.near_duplicates.append(
                    dict(match, jaccard=round(similarity, 4), train_question=train.question,
                         eval_question=evaluation.question)
                )

    report.near_duplicate_total = len(report.near_duplicates)
    report.near_duplicates.sort(key=lambda row: row["jaccard"], reverse=True)
    del report.near_duplicates[500:]
    report.passed = not (report.exact_question_overlaps or report.gold_chunk_overlaps)
    if report_path is not None:
        write_json(Path(report_path), asdict(report))
    return report
