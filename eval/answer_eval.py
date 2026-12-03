#!/usr/bin/env python3
"""Run an answer evaluation on a selected question split.

Modes:
  prepare  Retrieve top-10 passages with the production reranker and save them.
  run      Start llama-server and answer every prepared question.
  reclean  Re-clean saved raw answers without another model call.
  score    Score correctness, citation support, and abstention.

Use --split dev for tuning, fresh for the independent fixture, or holdout for
the clean candidate. The old test split is comparison-only. Every run needs an
explicit output directory; the directory must be empty unless --force is set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
OUT_DIR: Path | None = None
SPLIT = os.environ.get("NEXTLAB_SPLIT", "dev")
ALLOW_LEGACY = False
FORCE = False
QUESTIONS_PATH = Path(
    os.environ.get(
        "NEXTLAB_QUESTIONS",
        EVAL_DIR / "questions.v3.jsonl" if (EVAL_DIR / "questions.v3.jsonl").exists() else EVAL_DIR / "questions.jsonl",
    )
)
SOURCE_CHARS = int(os.environ.get("NEXTLAB_SOURCE_CHARS", "500"))
TOP_N = int(os.environ.get("NEXTLAB_TOP_N", "10"))
PROMPT_STYLE = os.environ.get("NEXTLAB_PROMPT", "compact")
sys.path.insert(0, str(REPO_ROOT))

from nextlab_rag.answering import clean_answer  # noqa: E402
LLAMA_SERVER = Path("/home/satyal/.cache/nextlab-tools/llama-b12081/llama-server")
MODEL = Path(os.environ.get("NEXTLAB_MODEL", "/tmp/opencode/models/LFM3-1.7B-Q8_0.gguf"))
PORT = 8099
TOP_K = 10
MAX_TOKENS = 160


def question_file(split: str = SPLIT) -> Path:
    if os.environ.get("NEXTLAB_QUESTIONS"):
        return QUESTIONS_PATH
    if split == "fresh":
        return EVAL_DIR / "fresh.v3.jsonl"
    if split == "holdout":
        return EVAL_DIR / "holdout.v4.jsonl"
    return QUESTIONS_PATH


def question_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_questions(split: str = SPLIT) -> list[dict[str, Any]]:
    path = question_file(split)
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    filter_split = "test" if split == "holdout" else split
    selected = [row for row in rows if row.get("split") == filter_split]
    if not selected:
        raise RuntimeError(f"{path} has no rows for split {split!r}")
    return selected


def read_prepared(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "items" in data:
        return data, data["items"]
    return {}, data


def require_out_dir() -> Path:
    if OUT_DIR is None:
        raise RuntimeError("--out-dir or NEXTLAB_ANSWER_DIR is required")
    return OUT_DIR


def check_prepared(prepared_meta: dict[str, Any], path: Path) -> None:
    expected = prepared_meta.get("question_hash") if prepared_meta else None
    if not expected:
        if not ALLOW_LEGACY:
            raise RuntimeError(
                f"{path} has no question hash. Re-run prepare or pass --allow-legacy."
            )
        return
    actual = question_hash(question_file(str(prepared_meta.get("split") or SPLIT)))
    if expected != actual:
        raise RuntimeError(
            f"{path} was prepared from a different question file. Re-run prepare."
        )


def prepare() -> int:
    from nextlab_rag.answering import _source_records
    from nextlab_rag.indexing import EMBEDDING_MODEL, _load_embedder, search_corpus

    out_dir = require_out_dir()
    if out_dir.exists() and any(out_dir.iterdir()) and not FORCE:
        raise RuntimeError(
            f"{out_dir} is not empty; choose a new directory or pass --force"
        )
    questions = load_questions()
    embedder = _load_embedder(EMBEDDING_MODEL, REPO_ROOT / ".rag" / "cache")
    prepared = {}
    for index, question in enumerate(questions, 1):
        hits = search_corpus(
            question["question"],
            REPO_ROOT,
            model_name=EMBEDDING_MODEL,
            embedder=embedder,
            limit=TOP_K,
            rerank=True,
        )
        prepared[question["qid"]] = {
            "qid": question["qid"],
            "question": question["question"],
            "question_type": question["question_type"],
            "answer": question["answer"],
            "answer_aliases": question.get("answer_aliases", []),
            "required_facts": question.get("required_facts", []),
            "answerable": bool(question.get("answerable")),
            "gold_chunk_ids": question.get("gold_chunk_ids", []),
            "sources": _source_records(hits),
        }
        print(f"{index}/{len(questions)} {question['qid']}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "questions": str(question_file(SPLIT)),
        "question_hash": question_hash(question_file(SPLIT)),
        "split": SPLIT,
        "items": prepared,
    }
    (out_dir / "prepared.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


def window_text(text: str, question: str, max_chars: int = 500) -> str:
    """Keep the query-relevant window of a long chunk.

    Ten full 1,200-character passages make prompt processing dominate the run.
    A sentence window keeps the evidence and cuts prefill by about half.
    """
    if len(text) <= max_chars:
        return text
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    if not sentences:
        return text[:max_chars]
    query_words = {word for word in normalize(question).split() if len(word) > 2}
    best_start = 0
    best_score = -1
    for start in range(len(sentences)):
        block = []
        length = 0
        for end in range(start, len(sentences)):
            sentence = sentences[end]
            if length + len(sentence) + 1 > max_chars and block:
                break
            block.append(sentence)
            length += len(sentence) + 1
        score = len(query_words & set(normalize(" ".join(block)).split()))
        if score > best_score:
            best_score = score
            best_start = start
    block = []
    length = 0
    for sentence in sentences[best_start:]:
        if length + len(sentence) + 1 > max_chars and block:
            break
        block.append(sentence)
        length += len(sentence) + 1
    return " ".join(block)


def evidence_prompt(question: str, sources: list[dict]) -> list[dict[str, str]]:
    notes = "\n\n".join(
        f"{source['id']}: {window_text(source['passage_text'], question, 1200)}"
        for source in sources
    )
    system = (
        "You are a careful evidence-first answerer. Read every note. First list the labels that "
        "contain a fact needed to answer, with the fact in five words or fewer. Then write ANSWER: "
        "followed by one short answer sentence with one to three labels. Use only the notes. If no "
        "note answers the question, write ANSWER: NOT FOUND."
    )
    user = f"Notes:\n\n{notes}\n\nQuestion: {question}\nEvidence:"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def clean_evidence(raw: str, sources: list[dict]) -> tuple[str, bool]:
    match = re.search(r"ANSWER\s*:\s*(.+)$", raw, re.IGNORECASE | re.DOTALL)
    candidate = match.group(1).strip() if match else raw
    return clean_answer(candidate, sources)


def wait_ready(timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(0.5)
    raise RuntimeError("llama-server did not become ready")


def post_chat(messages: list[dict[str, str]]) -> tuple[str, str | None]:
    payload = {
        "model": "local",
        "messages": messages,
        "temperature": 0,
        "top_p": 1,
        "seed": 42,
        "max_tokens": MAX_TOKENS,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        body = json.loads(response.read())
    choice = body["choices"][0]
    return choice["message"]["content"].strip(), choice.get("finish_reason")


def run() -> int:
    from nextlab_rag.answering import (
        ABSTENTION_TEXT,
        _compact_prompt,
        clean_answer,
        target_only_refusal,
        validate_citations,
    )

    out_dir = require_out_dir()
    if (out_dir / "answers.jsonl").exists() and not FORCE:
        raise RuntimeError(
            f"{out_dir / 'answers.jsonl'} already exists; pass --force to resume or append"
        )
    prepared_meta, prepared = read_prepared(out_dir / "prepared.json")
    check_prepared(prepared_meta, out_dir / "prepared.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        str(LLAMA_SERVER),
        "-m",
        str(MODEL),
        "-c",
        "8192",
        "-t",
        "8",
        "-tb",
        "8",
        "-np",
        "1",
        "--jinja",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--no-warmup",
    ]
    log_path = out_dir / "server.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready()
            answers_path = out_dir / "answers.jsonl"
            done = set()
            if answers_path.exists():
                done = {json.loads(line)["qid"] for line in answers_path.open(encoding="utf-8") if line.strip()}
            qid_filter = {qid for qid in os.environ.get("NEXTLAB_QIDS", "").split(",") if qid}
            selected_items = [item for item in prepared.values() if not qid_filter or item["qid"] in qid_filter]
            with answers_path.open("a", encoding="utf-8") as sink:
                for index, item in enumerate(selected_items, 1):
                    if item["qid"] in done:
                        continue
                    sources = [
                        {
                            **source,
                            "passage_text": window_text(source["passage_text"], item["question"], SOURCE_CHARS),
                        }
                        for source in item["sources"][:TOP_N]
                    ]
                    status = "ok"
                    error = None
                    raw = ""
                    cleaned = ""
                    final = ""
                    abstained = False
                    refusal = None
                    citation = {"valid": False}
                    try:
                        messages = evidence_prompt(item["question"], sources) if PROMPT_STYLE == "evidence" else _compact_prompt(item["question"], sources)
                        raw, finish_reason = post_chat(messages)
                        if finish_reason == "length":
                            status = "truncated"
                        cleaned, changed = clean_evidence(raw, sources) if PROMPT_STYLE == "evidence" else clean_answer(raw, sources)
                        if cleaned in {ABSTENTION_TEXT, "NOT FOUND"}:
                            final = ABSTENTION_TEXT
                            abstained = True
                            refusal = "model_refused"
                        elif target_only_refusal(item["question"], cleaned, sources):
                            final = ABSTENTION_TEXT
                            abstained = True
                            refusal = "target_only"
                        else:
                            final = cleaned
                            abstained = False
                        citation = validate_citations(final, (source["id"] for source in sources))
                        # A failed citation check must never rewrite the answer into an
                        # abstention. Keep the answer and record the citation failure.
                    except TimeoutError as exc:
                        status = "timeout"
                        error = f"{type(exc).__name__}: {exc}"
                    except urllib.error.URLError as exc:
                        status = "timeout" if isinstance(exc.reason, TimeoutError) else "error"
                        error = f"{type(exc).__name__}: {exc}"
                    except Exception as exc:  # keep the run alive and make the failure visible
                        status = "error"
                        error = f"{type(exc).__name__}: {exc}"
                    record = {
                        "qid": item["qid"],
                        "status": status,
                        "error": error,
                        "question_type": item["question_type"],
                        "question": item["question"],
                        "gold_answer": item["answer"],
                        "gold_chunk_ids": item["gold_chunk_ids"],
                        "answerable": item["answerable"],
                        "raw_answer": raw,
                        "cleaned_answer": cleaned,
                        "final_answer": final,
                        "answer": final,
                        "abstained": abstained,
                        "refusal_check": refusal,
                        "citation_valid": citation["valid"],
                        "citation_failed": not citation["valid"],
                        "cited_labels": re.findall(r"\[(S\d+)\]", final),
                        "sources": [
                            {"id": source["id"], "chunk_id": source["chunk_id"], "title": source["title"]}
                            for source in sources
                        ],
                    }
                    sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                    sink.flush()
                    print(f"{index}/{len(selected_items)} {item['qid']} [{status}] {final[:80]}", flush=True)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
    return 0


def normalize(text: str) -> str:
    text = text.lower().replace("–", "-").replace("—", "-")
    text = re.sub(r"[^a-z0-9%]+", " ", text)
    return " ".join(text.split())


def alias_match(answer: str, aliases: list[str]) -> bool:
    normalized = normalize(answer)
    for alias in aliases:
        candidate = normalize(alias)
        if not candidate:
            continue
        if re.search(rf"(?<!\w){re.escape(candidate)}(?!\w)", normalized):
            return True
    return False


def reclean() -> int:
    from nextlab_rag.answering import ABSTENTION_TEXT, clean_answer, target_only_refusal, validate_citations

    out_dir = require_out_dir()
    prepared_meta, prepared = read_prepared(out_dir / "prepared.json")
    check_prepared(prepared_meta, out_dir / "prepared.json")
    rows = [json.loads(line) for line in (out_dir / "answers.jsonl").open(encoding="utf-8")]
    out = []
    for row in rows:
        item = prepared[row["qid"]]
        sources = [
            {**source, "passage_text": window_text(source["passage_text"], item["question"])}
            for source in item["sources"]
        ]
        status = row.get("status", "ok")
        status = "ok" if status is None else status
        error = row.get("error")
        raw = row.get("raw_answer") or ""
        cleaned = ""
        final = ""
        abstained = False
        refusal = None
        citation = {"valid": False}
        try:
            cleaned, changed = clean_answer(raw, sources)
            if cleaned in {ABSTENTION_TEXT, "NOT FOUND"}:
                final = ABSTENTION_TEXT
                abstained = True
                refusal = "model_refused"
            elif target_only_refusal(item["question"], cleaned, sources):
                final = ABSTENTION_TEXT
                abstained = True
                refusal = "target_only"
            else:
                final = cleaned
                abstained = False
            citation = validate_citations(final, (source["id"] for source in sources))
            # Keep the answer on a citation failure; do not turn it into an abstention.
        except Exception as exc:
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
        out.append(
            {
                **row,
                "status": status,
                "error": error,
                "cleaned_answer": cleaned,
                "final_answer": final,
                "answer": final,
                "abstained": abstained,
                "refusal_check": refusal,
                "citation_valid": citation["valid"],
                "citation_failed": not citation["valid"],
                "cited_labels": re.findall(r"\[(S\d+)\]", final),
            }
        )
    (out_dir / "answers_reclean.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out), encoding="utf-8"
    )
    print("wrote", len(out), "recleaned answers")
    return 0


def score() -> int:
    out_dir = require_out_dir()
    prepared_meta, prepared = read_prepared(out_dir / "prepared.json")
    check_prepared(prepared_meta, out_dir / "prepared.json")
    answer_path = out_dir / "answers_reclean.jsonl"
    if not answer_path.exists():
        answer_path = out_dir / "answers.jsonl"
    rows = [json.loads(line) for line in answer_path.open(encoding="utf-8")]
    by_qid = {row["qid"]: row for row in rows}
    scored = []
    errors = []
    for qid, item in prepared.items():
        row = by_qid.get(qid)
        if row is None:
            errors.append({"qid": qid, "status": "error", "error": "missing answer row"})
            continue
        status = row.get("status", "ok")
        status = "ok" if status is None else status
        if status != "ok":
            errors.append({"qid": qid, "status": status, "error": row.get("error") or "answer status is not ok"})
            continue
        labels = set(row["cited_labels"])
        chunk_by_label = {source["id"]: source["chunk_id"] for source in item["sources"]}
        cited_chunks = {chunk_by_label[label] for label in labels if label in chunk_by_label}
        gold = set(item["gold_chunk_ids"])
        answerable = item["answerable"]
        if not answerable:
            correct = row["abstained"]
            misleading = not row["abstained"]
        else:
            correct = (not row["abstained"]) and alias_match(row["final_answer"], item["answer_aliases"] + [item["answer"]])
            misleading = False
        support = bool(cited_chunks & gold) if answerable else row["abstained"]
        both = gold.issubset(cited_chunks) if len(gold) > 1 else support
        scored.append(
            {
                **row,
                "correct": bool(correct),
                "misleading": bool(misleading),
                "citation_support": bool(support),
                "multi_hop_both": bool(both),
            }
        )
    answerable = [row for row in scored if row["answerable"]]
    unanswerable = [row for row in scored if not row["answerable"]]
    multi = [row for row in answerable if len(row["gold_chunk_ids"]) > 1]
    summary = {
        "n": len(scored),
        "n_questions": len(prepared),
        "n_missing_or_failed": len(errors),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "correct": sum(row["correct"] for row in scored),
        "answerable_correct": sum(row["correct"] for row in answerable),
        "answerable_rate": sum(row["correct"] for row in answerable) / max(1, len(answerable)),
        "unanswerable_refused": sum(row["abstained"] for row in unanswerable),
        "unanswerable_rate": sum(row["abstained"] for row in unanswerable) / max(1, len(unanswerable)),
        "misleading": sum(row["misleading"] for row in scored),
        "citation_support": sum(row["citation_support"] for row in answerable),
        "citation_support_rate": sum(row["citation_support"] for row in answerable) / max(1, len(answerable)),
        "multi_hop_n": len(multi),
        "multi_hop_both": sum(row["multi_hop_both"] for row in multi),
        "multi_hop_both_rate": sum(row["multi_hop_both"] for row in multi) / max(1, len(multi)),
        "abstained_total": sum(row["abstained"] for row in scored),
    }
    (out_dir / "scores.json").write_text(json.dumps({"summary": summary, "rows": scored, "errors": errors}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        "# LFM3-1.7B answer evaluation, dev split",
        "",
        f"Questions: {summary['n_questions']} ({summary['answerable']} answerable, {summary['unanswerable']} unanswerable); scored {summary['n']}.",
        "",
        "| Metric | Result |",
        "| --- | ---: |",
        f"| Answerable correct | {summary['answerable_correct']} / {summary['answerable']} ({summary['answerable_rate']:.1%}) |",
        f"| Unanswerable refused | {summary['unanswerable_refused']} / {summary['unanswerable']} ({summary['unanswerable_rate']:.1%}) |",
        f"| Misleading answers | {summary['misleading']} |",
        f"| Citation support | {summary['citation_support']} / {summary['answerable']} ({summary['citation_support_rate']:.1%}) |",
        f"| Multi-hop both chunks cited | {summary['multi_hop_both']} / {summary['multi_hop_n']} ({summary['multi_hop_both_rate']:.1%}) |",
        f"| Total abstentions | {summary['abstained_total']} / {summary['n']} |",
        f"| Missing or failed (not scored) | {summary['n_missing_or_failed']} |",
        "",
        "This legacy score uses alias matching. Use `eval/grade_answers.py` for required-fact scoring.",
        "",
    ]
    (out_dir / "scores.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    global ALLOW_LEGACY, FORCE, OUT_DIR, SPLIT
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "run", "reclean", "score"))
    parser.add_argument("--out-dir", help="output directory; also NEXTLAB_ANSWER_DIR")
    parser.add_argument(
        "--split",
        choices=("dev", "test", "fresh", "holdout"),
        default=os.environ.get("NEXTLAB_SPLIT", "dev"),
        help="question split to prepare or score",
    )
    parser.add_argument(
        "--allow-legacy",
        action="store_true",
        help="allow a prepared.json without a question hash",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow a non-empty output directory or an existing answers.jsonl",
    )
    args = parser.parse_args()
    configured = args.out_dir or os.environ.get("NEXTLAB_ANSWER_DIR")
    if not configured:
        parser.error("--out-dir or NEXTLAB_ANSWER_DIR is required")
    OUT_DIR = Path(configured)
    SPLIT = args.split
    ALLOW_LEGACY = args.allow_legacy
    FORCE = args.force
    if args.mode == "prepare":
        return prepare()
    if args.mode == "run":
        return run()
    if args.mode == "reclean":
        return reclean()
    return score()


if __name__ == "__main__":
    raise SystemExit(main())
