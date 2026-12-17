"""Apply document and chunk edits to an existing dataset."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import fields
from datetime import datetime, timezone
from inspect import signature
from pathlib import Path
from shutil import copy2, copymode, rmtree
from tempfile import TemporaryDirectory, mkdtemp
from typing import TYPE_CHECKING, Any

from nextlab.config import read_jsonl, redact_secrets, write_json, write_jsonl

from .adapters import WebCrawlerCollector, _raw_record, _sha256
from .interfaces import DataConfig, RawDocument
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
_CHUNK_TEXT_FIELDS = ("text", "section_heading", "title")
_CHUNK_FIELDS = {
    *_INHERITED, *_CHUNK_TEXT_FIELDS, "doc_id", "chunk_id", "section_level", "chunk_index",
    "review_correction_ids", "manual_redactions",
}
_ROW_ACTIONS = {"documents": ("added", "updated", "removed", "rechunked"), "chunks": ("added", "updated", "removed")}

Row = dict[str, Any]
Tables = dict[str, list[Row]]


def _chunk_config(config: DataConfig) -> Row:
    return {key: getattr(config, key) for key in _CHUNK_CONFIG}


def _effective_chunk_config(provenance: Row, manifest: Row) -> Row:
    saved = provenance.get("chunk_config") or manifest.get("config")
    return {key: saved[key] for key in _CHUNK_CONFIG if key in saved} if isinstance(saved, Mapping) else {}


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


@contextmanager
def _staging_directory(output: Path) -> Iterator[Path]:
    original_stat = output.stat()
    try:
        with TemporaryDirectory(prefix=".nextlab-", dir=output) as temporary:
            yield Path(temporary)
    except BaseException:
        os.utime(output, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        raise


def _publish(
    staged: Path, output: Path, changed_files: Sequence[str], manifest: Row, *, verify: Callable[[Path], Row],
) -> None:
    ledger = output / _LEDGER
    staged_ledger = staged / _LEDGER
    files = [*changed_files, _MANIFEST]
    if ledger.exists():
        staged_ledger.parent.mkdir()
        copy2(ledger, staged_ledger)
    else:
        write_jsonl(staged_ledger, [])
        files.insert(0, _LEDGER)
    manifest["file_hashes"] = _file_hashes(staged)
    write_json(staged / _MANIFEST, manifest)
    verify(staged)

    backup = Path(mkdtemp(prefix=".nextlab-backup-", dir=output))
    try:
        for name in files:
            if (output / name).exists():
                os.link(output / name, backup / name)
    except BaseException:
        rmtree(backup, ignore_errors=True)
        raise

    review_stat = ledger.parent.stat() if _LEDGER in files and ledger.parent.exists() else None
    create_review_dir = _LEDGER in files and review_stat is None
    attempted = []
    try:
        if create_review_dir:
            ledger.parent.mkdir()
        for name in files:
            attempted.append(name)
            (staged / name).replace(output / name)
        verify(output)
    except BaseException as error:
        failed = []
        for name in reversed(attempted):
            try:
                saved = backup / name
                if saved.exists():
                    os.replace(saved, output / name)
                else:
                    (output / name).unlink(missing_ok=True)
            except OSError:
                failed.append(name)
        if failed:
            error.add_note(f"Could not restore {', '.join(failed)}. Backups are in {backup}")
        else:
            try:
                rmtree(backup)
            except OSError as cleanup_error:
                error.add_note(f"Could not remove backup directory {backup}. {cleanup_error}")
        if _LEDGER in files and not ledger.exists() and ledger.parent.exists():
            try:
                if create_review_dir:
                    ledger.parent.rmdir()
                else:
                    os.utime(ledger.parent, ns=(review_stat.st_atime_ns, review_stat.st_mtime_ns))
            except OSError as cleanup_error:
                error.add_note(f"Could not restore {ledger.parent}. {cleanup_error}")
        raise
    else:
        rmtree(backup, ignore_errors=True)


def _publish_update(output: Path, before: Tables, after: Tables, manifest: Row) -> None:
    with _staging_directory(output) as staged:
        changed_files = []
        for table, filename in _TABLES.items():
            if before[table] == after[table]:
                copy2(output / filename, staged / filename)
            else:
                id_key = "chunk_id" if table == "chunks" else "doc_id"
                _stage_rows(output / filename, staged / filename, before[table], after[table], id_key)
                copymode(output / filename, staged / filename)
                changed_files.append(filename)
        _publish(staged, output, changed_files, manifest, verify=verify_dataset)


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
            chunk_config = _chunk_config(pipeline.config)
            if any(_effective_chunk_config(row, manifest) != chunk_config for row in after["provenance"]):
                for key in _CHUNK_CONFIG:
                    config.pop(key)
                config.update(_effective_chunk_config({}, manifest))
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
            _publish_update(output, before, after, manifest)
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
        if dry_run and isinstance(pipeline.collector, WebCrawlerCollector):
            crawl = pipeline.collector.collect
            try:
                signature(crawl).bind(config, dry_run=True)
            except TypeError as exc:
                raise ValueError("WebCrawlerCollector subclass must accept dry_run for dry-run updates") from exc
            incoming.extend(crawl(config, dry_run=True))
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


def _has_content(document: Row) -> bool:
    values = [document.get("text"), *(text for _, _, text in _sections(document))]
    return any(isinstance(value, str) and value.strip() for value in values)


def _normalized(pipeline: DataPipeline, source: RawDocument | Mapping[str, Any]) -> tuple[Row, RawDocument, Row, set[str]]:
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
    normalized = {**extras, **pipeline.normalizer.normalize(raw, pipeline.config)}
    document, redactions = pipeline.redactor.redact(normalized)
    _unique_ids([document], "doc_id", "incoming documents")
    if not isinstance(document.get("canonical_url", ""), str):
        raise ValueError("canonical_url must be a string")
    document["content_sha256"] = _content_hash(document)
    redacted_fields = {
        key for key in normalized.keys() | document.keys()
        if key != "content_sha256" and normalized.get(key) != document.get(key)
    }
    return document, raw, redactions, redacted_fields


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


def _inherit_document_fields(source: Mapping[str, Any], docs: Mapping[str, Row], by_url: Mapping[str, list[str]]) -> Row:
    doc_id = source.get("doc_id")
    if not isinstance(doc_id, str) or doc_id not in docs:
        url = source.get("canonical_url")
        doc_id = _resolve_url(url, by_url) if isinstance(url, str) else None
    previous = docs[doc_id] if doc_id is not None else {}
    inherited = {key: previous[key] for key in _RAW_FIELDS - {"doc_id"} if key in previous}
    return {**inherited, **source}


def _correction_ids(row: Row, known: set[str]) -> None:
    identifiers = row.get("review_correction_ids", [])
    if not isinstance(identifiers, list) or any(not isinstance(value, str) for value in identifiers):
        raise ValueError("review_correction_ids must be a list of strings")
    unknown = set(identifiers) - known
    if unknown:
        raise ValueError(f"Unknown review_correction_ids: {', '.join(sorted(unknown))}")


def _provenance(
    previous: Row,
    old: Row | None,
    document: Row,
    raw: RawDocument,
    redactions: Row,
    timestamp: str,
    *,
    preserve_content_redactions: bool = False,
    changed_fields: set[str] | frozenset[str] = frozenset(),
    redacted_fields: set[str] | frozenset[str] = frozenset(),
) -> Row:
    row = deepcopy(previous)
    if preserve_content_redactions:
        previous_redactions = previous.get("redactions")
        total: Counter[str] = Counter(previous_redactions if isinstance(previous_redactions, Mapping) else {})
        meta: dict[str, dict[str, int]] = {
            key: dict(value)
            for key, value in (previous.get("metadata_redactions") or {}).items()
            if isinstance(value, Mapping)
        }
        overwritten = changed_fields | redacted_fields
        for key in list(meta):
            if key == "*" or (set(key.split(",")) & overwritten):
                total.subtract(meta.pop(key))
        total = +total
        if redactions:
            bucket = ",".join(sorted(redacted_fields)) if redacted_fields else "*"
            meta[bucket] = dict(redactions)
            total.update(redactions)
        merged_redactions = dict(total)
        if meta:
            row["metadata_redactions"] = meta
        else:
            row.pop("metadata_redactions", None)
    else:
        merged_redactions = dict(redactions)
        row.pop("metadata_redactions", None)
    row.update(
        doc_id=document["doc_id"], canonical_url=document.get("canonical_url", ""),
        content_sha256=document["content_sha256"], redactions=merged_redactions, updated_at=timestamp,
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


def _propagate_metadata(chunk: Row, metadata_updates: Row) -> Row:
    updated = {**chunk, **metadata_updates}
    manual = updated.get("manual_redactions")
    if isinstance(manual, Mapping) and metadata_updates:
        remaining = {key: value for key, value in manual.items() if key not in metadata_updates}
        if remaining:
            updated["manual_redactions"] = remaining
        else:
            updated.pop("manual_redactions", None)
    return updated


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

        chunks_by_doc: dict[str, list[Row]] = defaultdict(list)
        for chunk in before["chunks"]:
            chunks_by_doc[chunk["doc_id"]].append(chunk)
        chunk_config = _chunk_config(pipeline.config)
        targets = set()
        replacements = {}
        for source in incoming:
            metadata_fields = set()
            use_url = True
            if isinstance(source, Mapping) and "text" not in source and "sections" not in source:
                metadata_fields = source.keys() - {"doc_id"}
                use_url = bool(source.get("canonical_url"))
                source = _inherit_document_fields(source, docs, by_url)
            document, raw, redactions, redacted_fields = _normalized(pipeline, source)
            doc_id = document["doc_id"]
            url = document.get("canonical_url", "") if use_url else ""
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
            correction_fields = document
            preserve_chunks = False
            preserve_content_redactions = False
            changed_fields: set[str] = set()
            if old is not None:
                if (
                    document.get("capture_completeness") != "unavailable"
                    and _has_content(old) and not _has_content(document)
                ):
                    raise ValueError(f"Cannot replace document {doc_id} with empty content")
                saved_config = _effective_chunk_config(provenance.get(doc_id, {}), manifest)
                chunking_changed = bool(saved_config) and saved_config != chunk_config
                document = {**old, **document}
                for key in ("canonical_url", "title", "source_path"):
                    if not document.get(key) and key in old:
                        document[key] = old[key]
                metadata_changed = any(document.get(key) != old.get(key) for key in metadata_fields)
                needs_rechunk = force or chunking_changed or rechunk_all or doc_id in requested
                if _unchanged(old, document) and not (metadata_changed or needs_rechunk):
                    _record(summary, "documents", "unchanged", doc_id)
                    continue
                content_same = _content_hash(old) == document["content_sha256"] and _sections(old) == _sections(document)
                preserve_chunks = content_same and not needs_rechunk
                content_redacted = bool(redacted_fields & {"text", "sections"})
                preserve_content_redactions = content_same and not content_redacted
                changed_fields = {
                    key for key in old.keys() | document.keys()
                    if key not in ("text", "sections", "content_sha256") and old.get(key) != document.get(key)
                }
            if "review_correction_ids" in correction_fields:
                _correction_ids(correction_fields, corrections)
            document["doc_id"] = doc_id
            docs[doc_id] = document
            provenance[doc_id] = _provenance(
                provenance.get(doc_id, {}),
                old,
                document,
                raw,
                redactions,
                timestamp,
                preserve_content_redactions=preserve_content_redactions,
                changed_fields=changed_fields,
                redacted_fields=redacted_fields - {"text", "sections"},
            )
            if preserve_chunks:
                metadata_updates = {
                    key: document[key] for key in _INHERITED
                    if key in document and document[key] != old.get(key)
                }
                replacements[doc_id] = [_propagate_metadata(chunk, metadata_updates) for chunk in chunks_by_doc[doc_id]]
            else:
                provenance[doc_id]["chunk_config"] = chunk_config
                replacements[doc_id] = pipeline.chunker.chunk(document, pipeline.config)
            _record(summary, "documents", "added" if old is None else "updated", doc_id)

        for doc_id in removed:
            docs.pop(doc_id)
            provenance.pop(doc_id, None)
            _record(summary, "documents", "removed", doc_id)
        for doc_id, document in docs.items():
            if doc_id not in replacements and (rechunk_all or doc_id in requested):
                replacements[doc_id] = pipeline.chunker.chunk(document, pipeline.config)
                provenance[doc_id] = {**provenance[doc_id], "chunk_config": chunk_config}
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
    previous_counts = previous.get("manual_redactions", {})
    for field in row:
        if field in _CHUNK_TEXT_FIELDS:
            redactor_field = "text"
        elif field not in _CHUNK_FIELDS:
            redactor_field = "metadata"
        else:
            continue
        if pipeline.config.redactor != "none":
            result, redactions = pipeline.redactor.redact({redactor_field: row[field]})
            row[field] = result[redactor_field]
            if redactions:
                counts[field] = redactions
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
            if "manual_redactions" in patch:
                raise ValueError("manual_redactions is managed by the pipeline")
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
            for field in ("section_heading", "title", "canonical_url", "source_type"):
                if field in row and not isinstance(row[field], str):
                    raise ValueError(f"{field} must be a string")
            for field in ("rights_status", "license_status"):
                if field in row and not isinstance(row[field], str):
                    raise ValueError(f"{field} must be a string")
            for field in ("section_level", "chunk_index"):
                if field in row and (not isinstance(row[field], int) or isinstance(row[field], bool)):
                    raise ValueError(f"{field} must be an integer")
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
