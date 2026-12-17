"""Apply document and chunk edits to an existing dataset."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from shutil import copy2, copymode
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from nextlab.config import read_jsonl, redact_secrets, write_json

from .adapters import WebCrawlerCollector, _raw_record, _sha256
from .interfaces import RawDocument
from .pipeline import (
    _CHUNKS,
    _CORPUS_FILES,
    _DOCUMENTS,
    _LEDGER,
    _MANIFEST,
    _PROVENANCE,
    _file_hashes,
    _unique_ids,
    _validate_rows,
    verify_dataset,
)

if TYPE_CHECKING:
    from .pipeline import DataPipeline

_TABLES = {"documents": _DOCUMENTS, "chunks": _CHUNKS, "provenance": _PROVENANCE}
_CHUNK_CONFIG = ("chunker", "chunk_size", "chunk_overlap")
_RAW_FIELDS = {field.name for field in fields(RawDocument)}
_INHERITED = ("canonical_url", "title", "source_type", "rights_status", "license_status")
_ROW_ACTIONS = {"documents": ("added", "updated", "removed", "rechunked"), "chunks": ("added", "updated", "removed")}

Row = dict[str, Any]
Tables = dict[str, list[Row]]


def _summary() -> Row:
    summary: Row = {}
    for table, actions in _ROW_ACTIONS.items():
        summary[f"{table}_unchanged"] = 0
        singular = "doc" if table == "documents" else "chunk"
        for action in actions:
            summary[f"{table}_{action}"] = 0
            summary[f"{action}_{singular}_ids"] = []
    return summary


def _record(summary: Row, table: str, action: str, identifier: str) -> None:
    summary[f"{table}_{action}"] += 1
    if action != "unchanged":
        singular = "doc" if table == "documents" else "chunk"
        summary[f"{action}_{singular}_ids"].append(identifier)


def _chunk_delta(summary: Row, before: dict[str, Row], after: dict[str, Row]) -> None:
    for chunk_id, chunk in after.items():
        if chunk_id not in before:
            action = "added"
        else:
            action = "unchanged" if chunk == before[chunk_id] else "updated"
        _record(summary, "chunks", action, chunk_id)
    for chunk_id in before:
        if chunk_id not in after:
            _record(summary, "chunks", "removed", chunk_id)


def _redaction_counts(tables: Tables) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in tables["provenance"]:
        counts.update(row.get("redactions") or {})
    for row in tables["chunks"]:
        for field_counts in row.get("manual_redactions", {}).values():
            counts.update(field_counts)
    return dict(counts)


def _stage_rows(source: Path, target: Path, before: list[Row], after: list[Row], id_key: str) -> None:
    # Keep the original JSON for rows that survive a rewrite unchanged.
    with source.open(encoding="utf-8", newline="") as existing:
        lines = (line for line in existing if line.strip())
        original = {row[id_key]: (row, line) for row, line in zip(before, lines, strict=True)}
    with target.open("w", encoding="utf-8", newline="") as staged:
        for row in after:
            old = original.get(row[id_key])
            if old is not None and old[0] == row:
                staged.write(old[1])
                if not old[1].endswith(("\r", "\n")):
                    staged.write("\n")
            else:
                staged.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _publish(output: Path, before: Tables, after: Tables, manifest: Row) -> None:
    original_stat = output.stat()
    try:
        with TemporaryDirectory(prefix=".nextlab-update-", dir=output) as temporary:
            staged = Path(temporary)
            changed_files = []
            for table, filename in _TABLES.items():
                if before[table] == after[table]:
                    copy2(output / filename, staged / filename)
                else:
                    id_key = "chunk_id" if table == "chunks" else "doc_id"
                    _stage_rows(output / filename, staged / filename, before[table], after[table], id_key)
                    copymode(output / filename, staged / filename)
                    changed_files.append(filename)
            (staged / _LEDGER).parent.mkdir()
            copy2(output / _LEDGER, staged / _LEDGER)
            manifest["file_hashes"] = _file_hashes(staged)
            write_json(staged / _MANIFEST, manifest)
            verify_dataset(staged)

            backup = staged / "backup"
            backup.mkdir()
            changed_files.append(_MANIFEST)
            for name in changed_files:
                if (output / name).exists():
                    os.link(output / name, backup / name)
            replaced = []
            try:
                for name in changed_files:
                    (staged / name).replace(output / name)
                    replaced.append(name)
                verify_dataset(output)
            except BaseException:
                for name in reversed(replaced):
                    if (backup / name).exists():
                        os.replace(backup / name, output / name)
                    else:
                        (output / name).unlink()
                raise
    except BaseException:
        os.utime(output, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        raise


def _execute(
    pipeline: DataPipeline,
    operation: str,
    mutate: Callable[[Tables, set[str], Row, bool, Row, str], Tables],
    dry_run: bool,
    dataset_version: str | None,
) -> Row:
    import fcntl

    output = Path(pipeline.config.output_dir)
    if not output.is_dir():
        raise ValueError(f"Dataset directory does not exist: {output}")
    descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH if dry_run else fcntl.LOCK_EX)
        for filename in _CORPUS_FILES:
            if not (output / filename).is_file():
                raise ValueError(f"Missing required dataset file {filename} in {output}")
        before = {table: read_jsonl(output / filename) for table, filename in _TABLES.items()}
        correction_ids = _unique_ids(read_jsonl(output / _LEDGER), "correction_id", "correction ledger")
        manifest_path = output / _MANIFEST
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        if not isinstance(manifest, dict):
            raise ValueError(f"Expected an object in {manifest_path}")
        previous_version = manifest.get("dataset_version")
        version_changed = dataset_version is not None and dataset_version != previous_version
        version = dataset_version if dataset_version is not None else manifest.get(
            "dataset_version", pipeline.config.dataset_version,
        )
        summary = _summary()
        timestamp = datetime.now(timezone.utc).isoformat()
        after = mutate(before, correction_ids, manifest, version_changed, summary, timestamp)
        _validate_rows(after["documents"], after["chunks"], after["provenance"])
        counts = {table: len(rows) for table, rows in after.items()}
        redactions = _redaction_counts(after)
        changed = version_changed or any(
            summary[f"{table}_{action}"] for table, actions in _ROW_ACTIONS.items() for action in actions
        )
        if changed and not dry_run:
            config = redact_secrets(pipeline.config)
            old_config = manifest.get("config")
            chunked_documents = any(summary[f"documents_{action}"] for action in ("added", "updated", "rechunked"))
            if not chunked_documents and isinstance(old_config, dict):
                for key in _CHUNK_CONFIG:
                    if key in old_config:
                        config[key] = old_config[key]
            config["dataset_version"] = version
            entry = {
                "timestamp": timestamp,
                "operation": operation,
                "summary": {key: value for key, value in summary.items() if isinstance(value, int)},
            }
            manifest.update(
                dataset_version=version, counts=counts, redaction_counts=redactions, config=config,
                last_update=entry, update_history=[*(manifest.get("update_history") or []), entry][-50:],
            )
            _publish(output, before, after, manifest)
        return {
            "dataset_dir": str(output), "dataset_version": version, "dry_run": dry_run, "changed": changed,
            "counts": counts, "summary": summary, "redaction_counts": redactions,
            "file_hashes": manifest["file_hashes"] if changed and not dry_run else _file_hashes(output),
        }
    finally:
        os.close(descriptor)


def _collect_documents(
    pipeline: DataPipeline,
    documents: Sequence[RawDocument | Mapping[str, Any]] | None,
    collect: bool | None,
    dry_run: bool,
) -> list[RawDocument | Mapping[str, Any]]:
    config = pipeline.config
    incoming = list(documents) if documents is not None else []
    if collect is True or (
        collect is None and documents is None
        and (pipeline._custom_collector or config.input_dir is not None or config.seed_urls)
    ):
        if dry_run and type(pipeline.collector) is WebCrawlerCollector:
            incoming.extend(pipeline.collector.collect(config, dry_run=True))
        else:
            incoming.extend(pipeline.collector.collect(config))
    return incoming


def _sections(document: Row) -> list[tuple[str, int, str]]:
    sections = document.get("sections") or [{"text": document.get("text", "")}]
    return [(row.get("heading", ""), row.get("level", 0), row.get("text", "")) for row in sections]


def _content_hash(document: Row) -> str:
    text = document.get("text")
    if not isinstance(text, str):
        text = "\n\n".join(text for _, _, text in _sections(document) if text)
    return _sha256(text)


def _normalized(pipeline: DataPipeline, source: RawDocument | Mapping[str, Any]) -> tuple[Row, RawDocument, Row]:
    extras = {}
    if isinstance(source, RawDocument):
        raw = source
    else:
        if not isinstance(source, Mapping):
            raise ValueError("Incoming document must be a RawDocument or a mapping")
        mapping = dict(source)
        url = mapping.get("canonical_url") or ""
        text = mapping.get("text") or "\n\n".join(text for _, _, text in _sections(mapping) if text)
        if not isinstance(url, str) or not isinstance(text, str):
            raise ValueError("Document canonical_url and text must be strings")
        raw = _raw_record(mapping, RawDocument(
            _sha256(url or text)[:16], url, "", text,
            rights_status=pipeline.config.rights_status, license_status=pipeline.config.license_status,
        ))
        extras = {key: value for key, value in mapping.items() if key not in _RAW_FIELDS}
    document, redactions = pipeline.redactor.redact({**extras, **pipeline.normalizer.normalize(raw, pipeline.config)})
    _unique_ids([document], "doc_id", "incoming documents")
    if not isinstance(document.get("canonical_url", ""), str):
        raise ValueError("canonical_url must be a string")
    document["content_sha256"] = _content_hash(document)
    return document, raw, redactions


def _unchanged(old: Row, new: Row) -> bool:
    return (
        _content_hash(old) == new["content_sha256"]
        and _sections(old) == _sections(new)
        and (not new.get("title") or new["title"] == old.get("title"))
        and all(old[key] == new.get(key) for key in ("rights_status", "license_status") if key in old)
    )


def _resolve_url(url: str, by_url: Mapping[str, list[str]]) -> str | None:
    matches = by_url.get(url, [])
    if len(matches) > 1:
        raise ValueError(f"Ambiguous canonical_url: {url}")
    return matches[0] if matches else None


def _correction_ids(row: Row, known: set[str]) -> None:
    identifiers = row.get("review_correction_ids", [])
    if not isinstance(identifiers, list) or any(not isinstance(value, str) for value in identifiers):
        raise ValueError("review_correction_ids must be a list of strings")
    unknown = set(identifiers) - known
    if unknown:
        raise ValueError(f"Unknown review_correction_ids: {', '.join(sorted(unknown))}")


def _provenance(
    previous: Row, old: Row | None, document: Row, raw: RawDocument, redactions: Row, timestamp: str,
) -> Row:
    row = deepcopy(previous)
    row.update(
        doc_id=document["doc_id"], canonical_url=document.get("canonical_url", ""),
        content_sha256=document["content_sha256"], redactions=redactions, updated_at=timestamp,
    )
    row["review_correction_ids"] = list(dict.fromkeys([
        *row.get("review_correction_ids", []),
        *(old or {}).get("review_correction_ids", []),
        *document.get("review_correction_ids", []),
    ]))
    if raw.source_path is not None or old is None:
        row["source_path"] = raw.source_path
    if old is not None:
        prior_hash = _content_hash(old)
        if prior_hash != document["content_sha256"]:
            row["previous_content_sha256s"] = [*row.get("previous_content_sha256s", []), prior_hash]
    return row


def _replace_chunks(
    originals: list[Row], replacements: dict[str, list[Row]], removed: set[str], summary: Row,
) -> list[Row]:
    affected = replacements.keys() | removed
    old = {chunk["chunk_id"]: chunk for chunk in originals if chunk["doc_id"] in affected}
    new = [chunk for chunks in replacements.values() for chunk in chunks]
    _unique_ids(new, "chunk_id", "regenerated chunks")
    _chunk_delta(summary, old, {chunk["chunk_id"]: chunk for chunk in new})

    chunks = []
    pending = replacements.copy()
    for chunk in originals:
        doc_id = chunk["doc_id"]
        if doc_id in affected:
            chunks.extend(pending.pop(doc_id, ()))
        else:
            chunks.append(chunk)
    for remaining in pending.values():
        chunks.extend(remaining)
    return chunks


def update_dataset(
    pipeline: DataPipeline,
    *,
    documents: Sequence[RawDocument | Mapping[str, Any]] | None = None,
    collect: bool | None = None,
    remove_doc_ids: Sequence[str] = (),
    remove_urls: Sequence[str] = (),
    rechunk_doc_ids: Sequence[str] = (),
    rechunk_all: bool = False,
    force: bool = False,
    dry_run: bool = False,
    dataset_version: str | None = None,
) -> Row:
    def mutate(
        before: Tables, corrections: set[str], manifest: Row, version_changed: bool, summary: Row, timestamp: str,
    ) -> Tables:
        incoming = _collect_documents(pipeline, documents, collect, dry_run)
        if not (incoming or remove_doc_ids or remove_urls or rechunk_doc_ids or rechunk_all or version_changed):
            raise ValueError("Specify documents, removals, re-chunking, or a new dataset version")
        _unique_ids(before["documents"], "doc_id", "documents")
        _unique_ids(before["provenance"], "doc_id", "provenance")
        docs = {row["doc_id"]: row for row in before["documents"]}
        existing_ids = set(docs)
        provenance = {row["doc_id"]: row for row in before["provenance"]}
        by_url: dict[str, list[str]] = defaultdict(list)
        for doc_id, doc in docs.items():
            if doc.get("canonical_url"):
                by_url[doc["canonical_url"]].append(doc_id)

        removed = dict.fromkeys(remove_doc_ids)
        for url in remove_urls:
            doc_id = _resolve_url(url, by_url)
            if doc_id is None:
                raise ValueError(f"Unknown canonical_url to remove: {url}")
            removed[doc_id] = None
        requested = set(rechunk_doc_ids)
        unknown = (removed.keys() | requested) - docs.keys()
        if unknown:
            raise ValueError(f"Unknown doc_id: {', '.join(sorted(unknown))}")
        if removed.keys() & requested:
            raise ValueError("Cannot remove and re-chunk the same document")

        old_config = manifest.get("config")
        chunking_changed = isinstance(old_config, dict) and any(
            old_config.get(key) != getattr(pipeline.config, key) for key in _CHUNK_CONFIG
        )
        targets = set()
        replacements = {}
        for source in incoming:
            document, raw, redactions = _normalized(pipeline, source)
            doc_id = document["doc_id"]
            url = document.get("canonical_url", "")
            # Match against the original dataset, independent of the input order.
            if doc_id in existing_ids:
                if url and any(other != doc_id for other in by_url.get(url, ())):
                    raise ValueError(f"Conflicting doc_id and canonical_url for {doc_id}")
            elif url:
                doc_id = _resolve_url(url, by_url) or doc_id
            if doc_id in targets:
                raise ValueError(f"Duplicate target doc_id: {doc_id}")
            if doc_id in removed:
                raise ValueError(f"Cannot remove and update document {doc_id}")
            targets.add(doc_id)

            old = docs.get(doc_id)
            if old is not None and _unchanged(old, document) and not (
                force or chunking_changed or rechunk_all or doc_id in requested
            ):
                _record(summary, "documents", "unchanged", doc_id)
                continue
            if "review_correction_ids" in document:
                _correction_ids(document, corrections)
            if old is not None:
                document = {**old, **document}
                for key in ("canonical_url", "title", "source_path"):
                    if not document.get(key) and key in old:
                        document[key] = old[key]
            document["doc_id"] = doc_id
            docs[doc_id] = document
            provenance[doc_id] = _provenance(provenance.get(doc_id, {}), old, document, raw, redactions, timestamp)
            replacements[doc_id] = pipeline.chunker.chunk(document, pipeline.config)
            _record(summary, "documents", "added" if old is None else "updated", doc_id)

        for doc_id in removed:
            docs.pop(doc_id)
            provenance.pop(doc_id, None)
            _record(summary, "documents", "removed", doc_id)
        for doc_id, document in docs.items():
            if doc_id not in replacements and (rechunk_all or doc_id in requested):
                replacements[doc_id] = pipeline.chunker.chunk(document, pipeline.config)
                _record(summary, "documents", "rechunked", doc_id)
        return {
            "documents": list(docs.values()),
            "chunks": _replace_chunks(before["chunks"], replacements, set(removed), summary),
            "provenance": list(provenance.values()),
        }

    return _execute(pipeline, "documents", mutate, dry_run, dataset_version)


def _chunk_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing chunk_id in chunk edits")
    return value


def _redact_chunk(pipeline: DataPipeline, row: Row, previous: Row) -> None:
    counts = {}
    for field in ("text", "section_heading"):
        if not isinstance(row.get(field), str):
            continue
        if pipeline.config.redactor != "none":
            result, redactions = pipeline.redactor.redact({"text": row[field]})
            row[field] = result["text"]
            if redactions:
                counts[field] = redactions
        previous_counts = previous.get("manual_redactions", {})
        if field not in counts and row[field] == previous.get(field) and field in previous_counts:
            counts[field] = previous_counts[field]
    if counts:
        row["manual_redactions"] = counts
    else:
        row.pop("manual_redactions", None)


def update_dataset_chunks(
    pipeline: DataPipeline,
    *,
    add: Sequence[Mapping[str, Any]] = (),
    update: Sequence[Mapping[str, Any]] = (),
    upsert: Sequence[Mapping[str, Any]] = (),
    remove: Sequence[str] = (),
    dry_run: bool = False,
    dataset_version: str | None = None,
) -> Row:
    def mutate(
        before: Tables, corrections: set[str], _manifest: Row, _version_changed: bool, summary: Row, _timestamp: str,
    ) -> Tables:
        if not (add or update or upsert or remove or dataset_version is not None):
            raise ValueError("Specify chunk edits or a dataset version")
        _unique_ids(before["chunks"], "chunk_id", "chunks")
        original = {row["chunk_id"]: row for row in before["chunks"]}
        docs = {row["doc_id"]: row for row in before["documents"]}
        edits = [(operation, row) for operation, rows in (("add", add), ("update", update), ("upsert", upsert))
                 for row in rows]
        seen = set()
        for operation, row in edits:
            if not isinstance(row, Mapping):
                raise ValueError("Chunk edit must be a mapping")
            if "chunk_id" in row or operation == "update":
                chunk_id = _chunk_id(row.get("chunk_id"))
                if chunk_id in seen:
                    raise ValueError(f"Duplicate chunk_id in batch: {chunk_id}")
                seen.add(chunk_id)
        for chunk_id in remove:
            chunk_id = _chunk_id(chunk_id)
            if chunk_id in seen:
                raise ValueError(f"Conflicting or duplicate chunk_id in batch: {chunk_id}")
            if chunk_id not in original:
                raise ValueError(f"Unknown chunk_id: {chunk_id}")
            seen.add(chunk_id)

        available = original.keys() | seen
        next_manual: Counter[str] = Counter()
        next_index: Counter[str] = Counter()
        for row in original.values():
            if type(row.get("chunk_index")) is int:
                doc_id = row["doc_id"]
                next_index[doc_id] = max(next_index[doc_id], row["chunk_index"] + 1)

        edited = {}
        for operation, patch in edits:
            chunk_id = patch.get("chunk_id")
            previous = original.get(chunk_id)
            if previous is not None and operation == "add":
                raise ValueError(f"Duplicate chunk_id: {chunk_id}")
            if previous is None and operation == "update":
                raise ValueError(f"Unknown chunk_id: {chunk_id}")
            row = {**(previous or {}), **patch}
            doc_id = row.get("doc_id")
            if not isinstance(doc_id, str) or doc_id not in docs:
                raise ValueError(f"Chunk {chunk_id} references an unknown doc_id")
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"Chunk {chunk_id} must have non-empty text")
            if previous is None:
                if chunk_id is None:
                    while True:
                        next_manual[doc_id] += 1
                        chunk_id = f"{doc_id}-manual-{next_manual[doc_id]:03d}"
                        if chunk_id not in available:
                            break
                    available.add(chunk_id)
                parent = docs[doc_id]
                defaults = {field: parent[field] for field in _INHERITED if field in parent}
                row = {
                    **defaults, "section_heading": "", "section_level": 0, "chunk_index": next_index[doc_id],
                    "review_correction_ids": [], **row, "chunk_id": chunk_id,
                }
            if type(row.get("chunk_index")) is int:
                next_index[doc_id] = max(next_index[doc_id], row["chunk_index"] + 1)
            _correction_ids(row, corrections)
            _redact_chunk(pipeline, row, previous or {})
            edited[chunk_id] = row

        removed = set(remove)
        affected = {chunk_id: row for chunk_id, row in original.items() if chunk_id in removed or chunk_id in edited}
        _chunk_delta(summary, affected, edited)
        chunks = {**original, **edited}
        for chunk_id in remove:
            del chunks[chunk_id]
        return {**before, "chunks": list(chunks.values())}

    return _execute(pipeline, "chunks", mutate, dry_run, dataset_version)
