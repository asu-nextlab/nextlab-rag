"""Build and verify datasets and reviewed exports."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypeVar

from nextlab.config import ConfigError, read_jsonl, redact_secrets, sha256_file, write_json, write_jsonl

from .adapters import (
    DefaultNormalizer,
    LocalFilesCollector,
    NoOpRedactor,
    ParagraphChunker,
    PassthroughNormalizer,
    RegexPiiRedactor,
    SlidingWindowChunker,
    WebCrawlerCollector,
)
from .interfaces import Chunker, DataConfig, DocumentNormalizer, RawDocument, Redactor, SourceCollector

COLLECTORS: dict[str, Callable[[], SourceCollector]] = {"local_files": LocalFilesCollector, "web_crawler": WebCrawlerCollector}
NORMALIZERS: dict[str, Callable[[], DocumentNormalizer]] = {"default": DefaultNormalizer, "passthrough": PassthroughNormalizer}
REDACTORS: dict[str, Callable[[], Redactor]] = {"none": NoOpRedactor, "regex_pii": RegexPiiRedactor}
CHUNKERS: dict[str, Callable[[], Chunker]] = {"sliding_window": SlidingWindowChunker, "paragraph": ParagraphChunker}

_DOCUMENTS = "documents.jsonl"
_CHUNKS = "chunks.jsonl"
_PROVENANCE = "provenance.jsonl"
_LEDGER = "review/correction-ledger.jsonl"
_CORPUS_FILES = (_DOCUMENTS, _CHUNKS, _PROVENANCE, _LEDGER)
_MANIFEST = "manifest.json"
T = TypeVar("T")


def resolve_component(registry: Mapping[str, Callable[[], T]], name: str, kind: str) -> T:
    if not isinstance(name, str) or name not in registry:
        raise ConfigError(f"Unknown {kind} {name!r}. Choose from {', '.join(sorted(registry))}.")
    return registry[name]()


def _unique_ids(rows: list[dict[str, Any]], field: str, label: str) -> set[str]:
    ids = set()
    for row in rows:
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing {field} in {label}")
        if value in ids:
            raise ValueError(f"Duplicate {field} in {label}: {value}")
        ids.add(value)
    return ids


def _validate_rows(documents: list[dict], chunks: list[dict], provenance: list[dict]) -> None:
    doc_ids = _unique_ids(documents, "doc_id", "documents")
    if doc_ids != _unique_ids(provenance, "doc_id", "provenance"):
        raise ValueError("Document and provenance doc_id sets do not match")
    _unique_ids(chunks, "chunk_id", "chunks")
    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        doc_id, text = chunk.get("doc_id"), chunk.get("text")
        if not isinstance(doc_id, str) or doc_id not in doc_ids:
            raise ValueError(f"Chunk {chunk_id} references an unknown doc_id")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Chunk {chunk_id} must have non-empty text")
    for row in chain(documents, chunks):
        if not any(isinstance(row.get(key), str) and row[key].strip() for key in ("rights_status", "license_status")):
            raise ValueError(f"Missing rights or license status for {row.get('chunk_id', row['doc_id'])}")


def _file_hashes(directory: Path) -> dict[str, str]:
    return {name: sha256_file(directory / name) for name in _CORPUS_FILES}


def verify_dataset(dataset_dir: Path | str) -> dict[str, Any]:
    directory = Path(dataset_dir)
    for name in _CORPUS_FILES:
        if not (directory / name).is_file():
            raise ValueError(f"Missing required dataset file {name} in {directory}")
    try:
        documents, chunks, provenance, corrections = (read_jsonl(directory / name) for name in _CORPUS_FILES)
        _validate_rows(documents, chunks, provenance)
        _unique_ids(corrections, "correction_id", "correction ledger")
        hashes = _file_hashes(directory)
    except OSError as exc:
        raise ValueError(f"Could not read dataset in {directory}: {exc}") from exc
    return {
        "documents": len(documents),
        "chunks": len(chunks),
        "provenance": len(provenance),
        "file_hashes": hashes,
        "valid": True,
    }


class DataPipeline:
    def __init__(
        self,
        config: DataConfig,
        *,
        collector: SourceCollector | None = None,
        normalizer: DocumentNormalizer | None = None,
        redactor: Redactor | None = None,
        chunker: Chunker | None = None,
    ) -> None:
        self.config = config
        self._custom_collector = collector is not None
        self.collector = collector if collector is not None else resolve_component(COLLECTORS, config.collector, "collector")
        self.normalizer = normalizer if normalizer is not None else resolve_component(NORMALIZERS, config.normalizer, "normalizer")
        self.redactor = redactor if redactor is not None else resolve_component(REDACTORS, config.redactor, "redactor")
        self.chunker = chunker if chunker is not None else resolve_component(CHUNKERS, config.chunker, "chunker")

    def update(
        self,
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
    ) -> dict[str, Any]:
        from .updates import update_dataset

        return update_dataset(
            self, documents=documents, collect=collect, remove_doc_ids=remove_doc_ids,
            remove_urls=remove_urls, rechunk_doc_ids=rechunk_doc_ids, rechunk_all=rechunk_all,
            force=force, dry_run=dry_run, dataset_version=dataset_version,
        )

    def update_chunks(
        self,
        *,
        add: Sequence[Mapping[str, Any]] = (),
        update: Sequence[Mapping[str, Any]] = (),
        upsert: Sequence[Mapping[str, Any]] = (),
        remove: Sequence[str] = (),
        dry_run: bool = False,
        dataset_version: str | None = None,
    ) -> dict[str, Any]:
        from .updates import update_dataset_chunks

        return update_dataset_chunks(
            self, add=add, update=update, upsert=upsert, remove=remove,
            dry_run=dry_run, dataset_version=dataset_version,
        )

    def run(self) -> dict[str, Any]:
        documents, chunks, provenance = [], [], []
        redaction_counts: Counter[str] = Counter()
        for raw in self.collector.collect(self.config):
            normalized = self.normalizer.normalize(raw, self.config)
            document, redactions = self.redactor.redact(normalized)
            documents.append(document)
            chunks.extend(self.chunker.chunk(document, self.config))
            provenance.append({
                "doc_id": document["doc_id"],
                "canonical_url": document["canonical_url"],
                "source_path": raw.source_path,
                "content_sha256": document["content_sha256"],
                "redactions": redactions,
                "review_correction_ids": [],
            })
            redaction_counts.update(redactions)
        _validate_rows(documents, chunks, provenance)

        counts = {"documents": len(documents), "chunks": len(chunks), "provenance": len(provenance)}
        output = Path(self.config.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".nextlab-", dir=output) as temporary:
            staged = Path(temporary)
            write_jsonl(staged / _DOCUMENTS, documents)
            write_jsonl(staged / _CHUNKS, chunks)
            write_jsonl(staged / _PROVENANCE, provenance)
            return self._publish(staged, output, counts, redaction_counts)

    def _publish(
        self,
        staged: Path,
        output: Path,
        counts: dict[str, int],
        redaction_counts: Counter[str],
    ) -> dict[str, Any]:
        import fcntl
        import os

        directory_fd = os.open(output, os.O_RDONLY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX)
            ledger = output / _LEDGER
            if ledger.exists():
                _unique_ids(read_jsonl(ledger), "correction_id", "correction ledger")
            else:
                write_jsonl(ledger, [])
            hashes = {name: sha256_file(staged / name) for name in (_DOCUMENTS, _CHUNKS, _PROVENANCE)}
            hashes[_LEDGER] = sha256_file(ledger)
            manifest = {
                "dataset_version": self.config.dataset_version,
                "counts": counts,
                "redaction_counts": dict(redaction_counts),
                "file_hashes": hashes,
                "config": redact_secrets(self.config),
            }
            write_json(staged / _MANIFEST, manifest)
            for name in (_DOCUMENTS, _CHUNKS, _PROVENANCE, _MANIFEST):
                (staged / name).replace(output / name)
            verify_dataset(output)
            return manifest
        finally:
            os.close(directory_fd)


def run_reviewed_export(
    repo_root: Path, export_dir: Path, review_dir: Path, *, input_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    from nextlab_scraper.review_export import build_export

    root = repo_root.resolve()
    export = (root / export_dir).resolve()
    review = (root / review_dir).resolve()
    live_dataset = (root / "dataset").resolve()
    destinations = [export, review, review / "term-scan.json"]
    destinations.extend(export / name for name in (_DOCUMENTS, _CHUNKS, _PROVENANCE, "report.json", "report.md"))
    for destination in destinations:
        resolved = destination.resolve()
        if resolved.is_relative_to(live_dataset):
            raise ValueError("Reviewed export must use directories outside the live dataset")
        if not resolved.is_relative_to(root):
            raise ValueError("Reviewed export and review directories must be inside repo_root")
    return build_export(root, export_dir=export, review_dir=review, input_dirs=input_dirs)


def verify_reviewed_export(
    repo_root: Path, export_dir: Path, review_dir: Path | None = None,
) -> dict[str, Any]:
    from nextlab_scraper.review_export import verify_export

    return verify_export(repo_root, export_dir, review_dir)
