#!/usr/bin/env python3
"""Assemble a self-contained, private-release dataset bundle.

The bundle has JSONL tables for the reviewed corpus, a BEIR-style retrieval
benchmark, and the full RAG evaluation rows. It is private by default because
source rights remain unresolved.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
EVAL = ROOT / "eval"
OUT = ROOT / "release" / "nextlab-corpus-v2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def main() -> int:
    keep = ("README.md", "load_example.py")
    kept = {
        name: (OUT / name).read_bytes()
        for name in keep
        if (OUT / name).is_file()
    }
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for name, payload in kept.items():
        (OUT / name).write_bytes(payload)
    data = OUT / "data"
    bench = OUT / "benchmark"
    data.mkdir()
    (bench / "qrels").mkdir(parents=True)

    documents = list(read_jsonl(DATASET / "documents.jsonl"))
    chunks = list(read_jsonl(DATASET / "chunks.jsonl"))
    provenance = list(read_jsonl(DATASET / "provenance.jsonl"))
    ledger = DATASET / "review" / "correction-ledger.jsonl"
    questions = list(read_jsonl(EVAL / "questions.jsonl"))

    write_jsonl(data / "documents.jsonl", documents)
    write_jsonl(data / "chunks.jsonl", chunks)
    write_jsonl(data / "provenance.jsonl", provenance)
    shutil.copy2(ledger, data / "correction-ledger.jsonl")
    overlays = DATASET / "review" / "provenance-overlays.json"
    if overlays.is_file():
        shutil.copy2(overlays, data / "provenance-overlays.json")
    source_index = ROOT / "sources" / "index.jsonl"
    if source_index.is_file():
        shutil.copy2(source_index, data / "source-index.jsonl")

    write_jsonl(
        bench / "corpus.jsonl",
        (
            {
                "_id": chunk["chunk_id"],
                "text": chunk.get("text", ""),
                "title": chunk.get("title", ""),
                "doc_id": chunk.get("doc_id"),
                "canonical_url": chunk.get("canonical_url"),
                "source_type": chunk.get("source_type"),
                "section_heading": chunk.get("section_heading"),
                "rights_status": chunk.get("rights_status"),
                "license_status": chunk.get("license_status"),
            }
            for chunk in chunks
        ),
    )
    write_jsonl(
        bench / "queries.jsonl",
        (
            {
                "_id": question["qid"],
                "text": question["question"],
                "question_type": question["question_type"],
                "split": question["split"],
                "answer": question["answer"],
                "answer_aliases": question.get("answer_aliases", []),
                "answerable": question.get("answerable", True),
            }
            for question in questions
        ),
    )
    write_jsonl(bench / "questions.jsonl", questions)

    for split in ("dev", "test"):
        with (bench / "qrels" / f"{split}.tsv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["query-id", "corpus-id", "score"])
            for question in questions:
                if question["split"] != split:
                    continue
                for chunk_id in question.get("gold_chunk_ids", []):
                    writer.writerow([question["qid"], chunk_id, 1])

    counts = {
        "documents": len(documents),
        "chunks": len(chunks),
        "provenance_records": len(provenance),
        "corrections": sum(1 for _ in read_jsonl(ledger)),
        "questions": len(questions),
        "question_types": dict(sorted(Counter(q["question_type"] for q in questions).items())),
        "splits": dict(sorted(Counter(q["split"] for q in questions).items())),
        "answerable": sum(1 for q in questions if q.get("answerable")),
    }
    files = sorted(path for path in OUT.rglob("*") if path.is_file())
    manifest = {
        "name": "nextlab-corpus",
        "version": "2.2",
        "created": "2026-11-20",
        "private": True,
        "counts": counts,
        "files": {
            path.relative_to(OUT).as_posix(): {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in files
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with (OUT / "checksums.sha256").open("w", encoding="utf-8") as handle:
        for path in sorted(OUT.rglob("*")):
            if path.is_file() and path.name != "checksums.sha256":
                handle.write(f"{sha256(path)}  {path.relative_to(OUT).as_posix()}\n")
    print(json.dumps(counts, indent=2))
    print("files", len(files) + 2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
