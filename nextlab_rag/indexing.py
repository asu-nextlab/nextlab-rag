from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import pickle
import re
import resource
import signal
import shutil
import socket
import sqlite3
import tempfile
import threading
import time
import uuid
import zlib
from collections import Counter
from contextlib import ExitStack, closing, contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from io import BytesIO, TextIOWrapper
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Iterator
from zipfile import BadZipFile

import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.local.distances import EPSILON
from qdrant_client.local.qdrant_local import QdrantLocal

from .errors import IndexNotReadyError, RagError

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RETRIEVAL_MODES = ("hybrid", "dense", "bm25")
COLLECTION_NAME = "nextlab_rag"
DENSE_VECTOR_NAME = "dense"
TEXT_FIELD = "passage_text"
SCHEMA_VERSION = 2
CHECKPOINT_TIMEOUT_SECONDS = 300.0
MAX_PASSAGE_TOKENS = 384
MAX_PASSAGE_CHARS = 1200
PASSAGE_OVERLAP_CHARS = 120
EMBED_BATCH_SIZE = 32
_REQUIRED_FILES = (
    "chunks.jsonl",
    "documents.jsonl",
    "provenance.jsonl",
    "review/correction-ledger.jsonl",
)
_UNCERTAINTIES_FILE = "review/uncertainties.jsonl"
_TOKEN_RE = re.compile(r"[^\W_]+")
_DOC_LEN_BITS = 13
_BM25_K1 = 1.2
_BM25_B = 0.75
_MODEL_METADATA: dict[str, tuple[str, str]] = {}
_MODEL_FILE_HASHES: dict[tuple[str, int, int, int, int], str] = {}
_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class Passage:
    text: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class Corpus:
    chunks: list[dict[str, Any]]
    chunks_by_id: dict[str, dict[str, Any]]
    documents: dict[str, dict[str, Any]]
    provenance: dict[str, dict[str, Any]]
    corrections: dict[str, dict[str, Any]]
    uncertainties: list[dict[str, Any]]
    uncertainties_by_doc: dict[str, list[dict[str, Any]]]
    file_hashes: dict[str, str]


_VALIDATED_INDEX_CACHE: dict[tuple[Any, ...], tuple[Path, dict[str, Any], Corpus]] = {}
_PassageKey = tuple[str, str, int, int, str, tuple[str, ...]]


@dataclass(frozen=True)
class _IndexUpdate:
    previous_count: int
    vectors: dict[_PassageKey, np.ndarray]
    rebuild_reason: str | None = None


class CheckpointTimeoutError(RagError):
    """Raised when indexing does not advance its durable checkpoint in time."""


def split_passages(
    text: str,
    *,
    token_count: Callable[[str], int],
    max_tokens: int = MAX_PASSAGE_TOKENS,
    max_chars: int = MAX_PASSAGE_CHARS,
    overlap_chars: int = PASSAGE_OVERLAP_CHARS,
) -> list[Passage]:
    """Split text into overlapping passages and verify each with the model tokenizer."""
    return list(_iter_passages(
        text, token_count=token_count, max_tokens=max_tokens,
        max_chars=max_chars, overlap_chars=overlap_chars,
    ))


def _iter_passages(
    text: str,
    *,
    token_count: Callable[[str], int],
    max_tokens: int = MAX_PASSAGE_TOKENS,
    max_chars: int = MAX_PASSAGE_CHARS,
    overlap_chars: int = PASSAGE_OVERLAP_CHARS,
) -> Iterator[Passage]:
    if max_tokens < 1 or max_chars < 1 or overlap_chars < 0:
        raise ValueError("passage limits must be positive, with nonnegative overlap")
    if not text:
        return

    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = max(text.rfind(" ", start + 1, end), text.rfind("\n", start + 1, end))
            if boundary > start:
                end = boundary + 1

        while token_count(text[start:end]) > max_tokens:
            if end - start <= 1:
                raise RagError("a source span cannot fit within the BGE token limit")
            candidate = max(start + 1, start + (end - start) * 3 // 4)
            boundary = max(text.rfind(" ", start + 1, candidate), text.rfind("\n", start + 1, candidate))
            end = boundary + 1 if boundary > start else min(candidate, end - 1)
        if end <= start or token_count(text[start:end]) > max_tokens:
            raise RagError("a source span cannot fit within the BGE token limit")

        yield Passage(text[start:end], start, end)
        if end == len(text):
            break
        next_start = max(start + 1, end - overlap_chars)
        while next_start > start and next_start < len(text) and not text[next_start - 1].isspace() and not text[next_start].isspace():
            next_start -= 1
        start = next_start if next_start > start else end


def _parse_jsonl(path: Path, raw: bytes) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with TextIOWrapper(BytesIO(raw), encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RagError(f"expected an object in {path} line {line_number}")
            rows.append(value)
    return rows


def _unique_by(rows: Iterable[dict[str, Any]], key: str, label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise RagError(f"{label} row is missing {key}")
        if value in result:
            raise RagError(f"duplicate {key} in {label}: {value}")
        result[value] = row
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stat_signature(stat: os.stat_result) -> tuple[int, int, int, int]:
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _must_hash(stat: os.stat_result, now_ns: int) -> bool:
    return stat.st_size <= 1024 * 1024 or now_ns - stat.st_mtime_ns <= 2_000_000_000


def _corpus_paths(dataset_dir: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {name: dataset_dir / name for name in _REQUIRED_FILES}
    optional_uncertainties = dataset_dir / _UNCERTAINTIES_FILE
    if optional_uncertainties.is_file():
        paths[_UNCERTAINTIES_FILE] = optional_uncertainties
    for name, path in paths.items():
        if not path.is_file():
            raise RagError(f"required reviewed export file is missing: {name}")
    return paths


def _corpus_files_signature(dataset_dir: Path) -> tuple[tuple[Any, ...], ...]:
    now_ns = time.time_ns()
    rows = []
    for name, path in _corpus_paths(dataset_dir).items():
        stat = path.stat()
        digest = _sha256(path) if _must_hash(stat, now_ns) else None
        rows.append((name, *_stat_signature(stat), digest))
    return tuple(rows)


def _load_corpus(dataset_dir: Path) -> Corpus:
    rows = {}
    file_hashes = {}
    try:
        dir_fd = os.open(dataset_dir, os.O_RDONLY | os.O_DIRECTORY)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise RagError(f"required reviewed export file is missing: {_REQUIRED_FILES[0]}") from exc
    try:
        fcntl.flock(dir_fd, fcntl.LOCK_SH)
        for name, path in _corpus_paths(dataset_dir).items():
            raw = path.read_bytes()
            file_hashes[name] = hashlib.sha256(raw).hexdigest()
            rows[name] = _parse_jsonl(path, raw)
    finally:
        os.close(dir_fd)

    chunks = rows["chunks.jsonl"]
    documents = _unique_by(rows["documents.jsonl"], "doc_id", "documents")
    provenance = _unique_by(rows["provenance.jsonl"], "doc_id", "provenance")
    corrections = _unique_by(rows["review/correction-ledger.jsonl"], "correction_id", "correction ledger")
    uncertainties = rows.get(_UNCERTAINTIES_FILE, [])
    chunks_by_id: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")
        doc_id = chunk.get("doc_id")
        if not isinstance(chunk_id, str) or not chunk_id or chunk_id in chunks_by_id:
            raise RagError(f"chunk IDs must be present and unique: {chunk_id!r}")
        if doc_id not in documents or doc_id not in provenance:
            raise RagError(f"chunk {chunk_id} has no matching document and provenance row")
        if not isinstance(chunk.get("text"), str):
            raise RagError(f"chunk {chunk_id} has no text")
        chunks_by_id[chunk_id] = chunk
    if set(documents) != set(provenance):
        raise RagError("document and provenance doc_id sets do not match")
    uncertainties_by_doc: dict[str, list[dict[str, Any]]] = {}
    for row in uncertainties:
        doc_id = row.get("doc_id")
        if isinstance(doc_id, str):
            uncertainties_by_doc.setdefault(doc_id, []).append(row)
    return Corpus(
        chunks=chunks,
        chunks_by_id=chunks_by_id,
        documents=documents,
        provenance=provenance,
        corrections=corrections,
        uncertainties=uncertainties,
        uncertainties_by_doc=uncertainties_by_doc,
        file_hashes=file_hashes,
    )


def _corpus_fingerprint(file_hashes: dict[str, str]) -> str:
    encoded = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _model_metadata(model_name: str) -> tuple[str, str]:
    key = model_name.casefold()
    with _CACHE_LOCK:
        cached = _MODEL_METADATA.get(key)
    if cached is not None and cached[0] == version("fastembed"):
        return cached
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise RagError("FastEmbed is missing; install requirements-rag.txt") from exc
    entries = TextEmbedding.list_supported_models()
    entry = next((row for row in entries if row.get("model", "").casefold() == key), None)
    if entry is None:
        raise RagError(f"FastEmbed does not list the embedding model {model_name!r}")
    descriptor = json.dumps(entry, sort_keys=True, separators=(",", ":"), default=str).encode()
    metadata = version("fastembed"), hashlib.sha256(descriptor).hexdigest()
    with _CACHE_LOCK:
        _MODEL_METADATA[key] = metadata
    return metadata


def _resolve_model_metadata(model_name: str, embedder: Any | None = None) -> tuple[str, str]:
    metadata = getattr(embedder, "model_metadata", None)
    if not callable(metadata):
        return _model_metadata(model_name)
    result = metadata()
    if not isinstance(result, tuple) or len(result) != 2 or not all(
        isinstance(value, str) and value.strip() for value in result
    ):
        raise RagError("embedding model metadata must be a pair of non-empty strings")
    return result


def _model_file_hash(path: Path, now_ns: int) -> str:
    stat = path.stat()
    if _must_hash(stat, now_ns):
        return _sha256(path)
    key = (str(path), *_stat_signature(stat))
    with _CACHE_LOCK:
        digest = _MODEL_FILE_HASHES.get(key)
    if digest is None:
        digest = _sha256(path)
        with _CACHE_LOCK:
            _MODEL_FILE_HASHES[key] = digest
    return digest


def _model_artifact_identity(model_name: str, embedder: Any) -> dict[str, Any]:
    """Hash the actual loaded model and tokenizer files used by FastEmbed."""
    model = getattr(embedder, "model", None)
    model_dir_value = getattr(model, "_model_dir", None)
    if model_dir_value is not None:
        model_dir = Path(model_dir_value).resolve()
        now_ns = time.time_ns()
        files = {
            path.relative_to(model_dir).as_posix(): _model_file_hash(path, now_ns)
            for path in sorted(model_dir.rglob("*"))
            if path.is_file()
        }
        if not files:
            raise RagError(f"the loaded embedding model has no files to identify: {model_name}")
        revision = model_dir.name if model_dir.parent.name == "snapshots" else None
        return {
            "model": model_name,
            "source": "loaded-model-files",
            "revision": revision,
            "files": files,
        }

    injected = getattr(embedder, "artifact_identity", None)
    if isinstance(injected, dict):
        try:
            identity = json.loads(json.dumps(injected, sort_keys=True))
        except (TypeError, ValueError) as exc:
            raise RagError("injected embedding artifact identity must be JSON serializable") from exc
        if identity.get("revision") and identity.get("files"):
            return {"model": model_name, **identity}
    raise RagError("the loaded embedding model does not expose an immutable artifact identity")


def _passage_limits() -> dict[str, int]:
    return {
        "max_tokens": MAX_PASSAGE_TOKENS,
        "max_chars": MAX_PASSAGE_CHARS,
        "overlap_chars": PASSAGE_OVERLAP_CHARS,
    }


def _signature(
    file_hashes: dict[str, str],
    model_name: str,
    qdrant_version: str,
    fastembed_version: str,
    model_registry_hash: str,
    model_artifact_identity: dict[str, Any],
) -> str:
    identity = {
        "schema_version": SCHEMA_VERSION,
        "corpus_files": file_hashes,
        "embedding_model": model_name,
        "model_registry_sha256": model_registry_hash,
        "model_artifact_identity": model_artifact_identity,
        "qdrant_client_version": qdrant_version,
        "fastembed_version": fastembed_version,
        "passage_limits": _passage_limits(),
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(value, dict):
        raise RagError(f"expected a JSON object in {path}")
    return value


def _current_rss_bytes() -> int | None:
    try:
        with Path("/proc/self/statm").open(encoding="ascii") as stream:
            resident_pages = int(stream.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def _record_progress(
    path: Path,
    *,
    started: float,
    completed: int,
    total: int | None,
    model_stage: str,
) -> None:
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "pid": os.getpid(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "completed_passages": completed,
        "total_passages": total,
        "model_stage": model_stage,
        "rss_bytes": _current_rss_bytes(),
        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, separators=(",", ":")) + "\n")


@contextmanager
def _checkpoint_watchdog(timeout_seconds: float) -> Iterator[Callable[[], None]]:
    if timeout_seconds <= 0:
        raise ValueError("checkpoint timeout must be positive")
    if threading.current_thread() is not threading.main_thread():
        raise RagError("the checkpoint watchdog requires the main thread")
    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    if old_timer[0] or old_timer[1] or old_handler not in (signal.SIG_DFL, signal.SIG_IGN):
        raise RagError("checkpoint watchdog cannot replace an existing SIGALRM handler or timer")

    def timeout_handler(signum: int, frame: Any) -> None:
        del signum, frame
        raise CheckpointTimeoutError(
            f"indexing made no durable checkpoint progress for {timeout_seconds:g} seconds; "
            "the manifest checkpoint was left unchanged"
        )

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)

    def reset_after_checkpoint() -> None:
        signal.setitimer(signal.ITIMER_REAL, timeout_seconds)

    try:
        yield reset_after_checkpoint
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def _active_generation_dir(rag_dir: Path) -> Path | None:
    pointer = _read_json(rag_dir / "current.json")
    if not pointer:
        return None
    generation = pointer.get("generation")
    if not isinstance(generation, str) or generation in {"", ".."} or Path(generation).name != generation:
        raise IndexNotReadyError("the active index pointer is invalid")
    return rag_dir / "indexes" / generation


def _current(rag_dir: Path) -> tuple[Path, dict[str, Any]] | None:
    generation_dir = _active_generation_dir(rag_dir)
    if generation_dir is None:
        return None
    manifest = _read_json(generation_dir / "manifest.json")
    if manifest is None:
        raise IndexNotReadyError("the active index manifest is missing")
    return generation_dir, manifest


@contextmanager
def _index_lock(rag_dir: Path, *, record_owner: bool = True) -> Iterator[None]:
    rag_dir.mkdir(parents=True, exist_ok=True)
    lock_path = rag_dir / "index.lock"
    with lock_path.open("a+", encoding="utf-8") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RagError("another RAG command is already using local Qdrant storage") from exc
        if record_owner:
            stream.seek(0)
            stream.truncate()
            stream.write(json.dumps({"pid": os.getpid()}))
            stream.flush()
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _load_embedder(model_name: str, cache_dir: Path) -> Any:
    if model_name.startswith("hashing:"):
        from nextlab.rag.adapters import HashingEmbedder

        match = re.fullmatch(r"hashing:v1:([1-9][0-9]*)", model_name)
        if match is None:
            raise RagError(f"invalid hashing model name: {model_name!r}")
        return HashingEmbedder(int(match[1]))
    try:
        threads = max(1, int(os.environ.get("NEXTLAB_EMBED_THREADS", "4")))
    except ValueError as exc:
        raise RagError("NEXTLAB_EMBED_THREADS must be an integer") from exc
    for variable in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "ORT_NUM_THREADS"
    ):
        os.environ.setdefault(variable, str(threads))
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise RagError("FastEmbed is missing; install requirements-rag.txt") from exc
    return TextEmbedding(
        model_name=model_name,
        cache_dir=str(cache_dir),
        threads=threads,
        providers=["CPUExecutionProvider"],
    )


def _point_id(chunk_id: str, start: int, end: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"nextlab-rag:{chunk_id}:{start}:{end}"))


def _payloads(corpus: Corpus, token_count: Callable[[str], int]) -> Iterator[tuple[str, dict[str, Any]]]:
    for chunk in corpus.chunks:
        chunk_id = chunk["chunk_id"]
        doc_id = chunk["doc_id"]
        document = corpus.documents[doc_id]
        provenance = corpus.provenance[doc_id]
        correction_ids: list[str] = []
        for row in (chunk, document, provenance):
            value = row.get("review_correction_ids", [])
            if isinstance(value, list):
                correction_ids.extend(item for item in value if isinstance(item, str))
        correction_ids = list(dict.fromkeys(correction_ids))
        missing = [item for item in correction_ids if item not in corpus.corrections]
        if missing:
            raise RagError(f"chunk {chunk_id} references missing corrections: {', '.join(missing)}")
        text = chunk["text"]
        for passage in _iter_passages(text, token_count=token_count):
            yield (
                _point_id(chunk_id, passage.start_char, passage.end_char),
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    TEXT_FIELD: passage.text,
                    "passage_start_char": passage.start_char,
                    "passage_end_char": passage.end_char,
                    "review_correction_ids": correction_ids,
                },
            )


def _count_passages(corpus: Corpus, token_count: Callable[[str], int]) -> int:
    return sum(1 for _ in _payloads(corpus, token_count))


def _passage_key(payload: dict[str, Any]) -> _PassageKey:
    chunk_id = payload["chunk_id"]
    doc_id = payload["doc_id"]
    start = payload["passage_start_char"]
    end = payload["passage_end_char"]
    text = payload[TEXT_FIELD]
    corrections = payload["review_correction_ids"]
    if (
        not all(isinstance(value, str) and value for value in (chunk_id, doc_id, text))
        or type(start) is not int or type(end) is not int or not 0 <= start < end
        or not isinstance(corrections, list) or not all(isinstance(value, str) for value in corrections)
    ):
        raise IndexNotReadyError("an active passage has invalid reuse fields")
    return chunk_id, doc_id, start, end, text, tuple(corrections)


def _checkpoint_points_match(
    client: QdrantClient, corpus: Corpus, token_count: Callable[[str], int], completed: int
) -> bool:
    stored_count = _collection_count(client)
    if stored_count < completed or stored_count > completed + 128:
        return False
    rows = iter(_payloads(corpus, token_count))
    remaining = completed
    while remaining:
        expected_count = min(128, remaining)
        point_ids = [point_id for point_id, _ in islice(rows, expected_count)]
        if len(point_ids) != expected_count:
            return False
        found = client.retrieve(
            collection_name=COLLECTION_NAME, ids=point_ids, with_payload=False, with_vectors=False,
        )
        if len(found) != expected_count:
            return False
        remaining -= expected_count
    if stored_count == completed:
        return True
    # An interrupted upsert can persist part of a batch before its checkpoint.
    point_ids = [point_id for point_id, _ in islice(rows, 128)]
    found = client.retrieve(
        collection_name=COLLECTION_NAME, ids=point_ids, with_payload=False, with_vectors=False,
    ) if point_ids else []
    return len(found) == stored_count - completed


def _manifest_matches(
    manifest: dict[str, Any], *, signature: str, model_name: str, file_hashes: dict[str, str]
) -> bool:
    return (
        manifest.get("schema_version") == SCHEMA_VERSION
        and manifest.get("status") == "complete"
        and manifest.get("signature") == signature
        and manifest.get("embedding_model") == model_name
        and manifest.get("corpus_files") == file_hashes
    )


def _collection_count(client: QdrantClient) -> int:
    return int(client.count(collection_name=COLLECTION_NAME, exact=True).count)


def _ensure_text_index(client: QdrantClient) -> None:
    info = client.get_collection(COLLECTION_NAME)
    schema = info.payload_schema or {}
    if TEXT_FIELD in schema:
        return
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name=TEXT_FIELD,
        field_schema=models.TextIndexParams(
            type=models.TextIndexType.TEXT,
            tokenizer=models.TokenizerType.WORD,
            lowercase=True,
            scoring=models.TextScoringParams(type=models.TextScoringType.BM25),
        ),
        wait=True,
    )


def _sd_notify(message: str) -> None:
    notify_socket = os.environ.get("NOTIFY_SOCKET")
    if not notify_socket:
        return
    address = "\0" + notify_socket[1:] if notify_socket.startswith("@") else notify_socket
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as connection:
            connection.connect(address)
            connection.sendall(message.encode("utf-8"))
    except OSError as exc:
        raise RagError(f"could not notify the service manager through NOTIFY_SOCKET: {exc}") from exc


def index_corpus(
    repo_root: Path | str,
    *,
    dataset_dir: Path | str | None = None,
    rag_dir: Path | str | None = None,
    model_name: str = EMBEDDING_MODEL,
    embedder: Any | None = None,
    batch_size: int = EMBED_BATCH_SIZE,
    checkpoint_timeout_seconds: float = CHECKPOINT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Build or resume a staged local index and atomically publish its manifest."""
    return _index_corpus(
        repo_root, dataset_dir=dataset_dir, rag_dir=rag_dir, model_name=model_name,
        embedder=embedder, batch_size=batch_size, checkpoint_timeout_seconds=checkpoint_timeout_seconds,
    )


def update_index(
    repo_root: Path | str,
    *,
    dataset_dir: Path | str | None = None,
    rag_dir: Path | str | None = None,
    model_name: str = EMBEDDING_MODEL,
    embedder: Any | None = None,
    batch_size: int = EMBED_BATCH_SIZE,
    checkpoint_timeout_seconds: float = CHECKPOINT_TIMEOUT_SECONDS,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Publish an updated index, reusing dense vectors from a compatible generation."""
    return _index_corpus(
        repo_root, dataset_dir=dataset_dir, rag_dir=rag_dir, model_name=model_name,
        embedder=embedder, batch_size=batch_size, checkpoint_timeout_seconds=checkpoint_timeout_seconds,
        incremental=True, force_rebuild=force_rebuild,
    )


def _index_corpus(
    repo_root: Path | str,
    *,
    dataset_dir: Path | str | None,
    rag_dir: Path | str | None,
    model_name: str,
    embedder: Any | None,
    batch_size: int,
    checkpoint_timeout_seconds: float,
    incremental: bool = False,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    if batch_size < 1 or batch_size > 128:
        raise ValueError("batch_size must be between 1 and 128")
    started = time.monotonic()
    root = Path(repo_root).resolve()
    dataset = Path(dataset_dir).resolve() if dataset_dir else root / "dataset"
    storage = Path(rag_dir).resolve() if rag_dir else root / ".rag"
    progress_path = storage / "progress.jsonl"
    with _checkpoint_watchdog(checkpoint_timeout_seconds) as reset_checkpoint_timer, ExitStack() as stack:
        _sd_notify("READY=1\nWATCHDOG=1")
        if incremental:
            stack.enter_context(_index_lock(storage, record_owner=False))
        else:
            _record_progress(progress_path, started=started, completed=0, total=None, model_stage="startup")
        corpus = _load_corpus(dataset)
        if not incremental:
            _record_progress(progress_path, started=started, completed=0, total=None, model_stage="corpus_loaded")
        qdrant_version = version("qdrant-client")
        metadata = None
        if embedder is not None or not model_name.startswith("hashing:"):
            metadata = _resolve_model_metadata(model_name, embedder)
        fingerprint = _corpus_fingerprint(corpus.file_hashes)

        if not incremental:
            stack.enter_context(_index_lock(storage))
        if embedder is None:
            if not incremental:
                _record_progress(progress_path, started=started, completed=0, total=None, model_stage="model_loading")
            embedder = _load_embedder(model_name, storage / "cache")
        fastembed_version, registry_hash = metadata or _resolve_model_metadata(model_name, embedder)
        model_artifact_identity = _model_artifact_identity(model_name, embedder)
        if not incremental:
            _record_progress(progress_path, started=started, completed=0, total=None, model_stage="model_ready")
        signature = _signature(
            corpus.file_hashes,
            model_name,
            qdrant_version,
            fastembed_version,
            registry_hash,
            model_artifact_identity,
        )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": "building",
            "signature": signature,
            "corpus_fingerprint": fingerprint,
            "corpus_files": corpus.file_hashes,
            "qdrant_client_version": qdrant_version,
            "fastembed_version": fastembed_version,
            "model_registry_sha256": registry_hash,
            "model_artifact_identity": model_artifact_identity,
            "embedding_model": model_name,
            "dense_dimension": int(getattr(embedder, "embedding_size", 384)),
            "document_count": len(corpus.documents),
            "chunk_count": len(corpus.chunks),
            "passage_count": 0,
            "completed_passages": 0,
            "passage_limits": _passage_limits(),
        }
        update = None
        if incremental:
            update, unchanged = _plan_index_update(storage, manifest, force_rebuild)
            if unchanged is not None:
                active_dir, active_manifest = unchanged
                count = update.previous_count
                result = {**active_manifest, **_update_summary(update, count, count, changed=False)}
                failed = _cleanup_old_generations(active_dir.parent, active_dir.name)
                if failed:
                    result["cleanup_failed_generations"] = failed
                return result
        else:
            active = _current(storage)
            if active:
                active_dir, active_manifest = active
                if _manifest_matches(
                    active_manifest, signature=signature, model_name=model_name, file_hashes=corpus.file_hashes,
                ):
                    with closing(QdrantClient(path=str(active_dir / "qdrant"))) as client:
                        if _collection_count(client) == active_manifest.get("passage_count"):
                            count = int(active_manifest["passage_count"])
                            _record_progress(
                                progress_path, started=started, completed=count, total=count,
                                model_stage="already_complete",
                            )
                            return active_manifest
        return _build_generation(
            storage, manifest, corpus, embedder, batch_size, started, reset_checkpoint_timer, update,
        )


def _plan_index_update(
    storage: Path, manifest: dict[str, Any], force_rebuild: bool,
) -> tuple[_IndexUpdate, tuple[Path, dict[str, Any]] | None]:
    active_dir = None
    try:
        active_dir = _active_generation_dir(storage)
        active_manifest = _read_json(active_dir / "manifest.json") if active_dir is not None else {}
    except CheckpointTimeoutError:
        raise
    except (OSError, ValueError, RagError):
        active_manifest = None
    if active_manifest is None:
        reason = "forced" if force_rebuild else "active_manifest_unreadable"
        return _IndexUpdate(_recover_passage_count(active_dir), {}, reason), None

    count = active_manifest.get("passage_count")
    valid_count = type(count) is int and count >= 0
    previous_count = count if valid_count else _recover_passage_count(active_dir)
    if force_rebuild:
        return _IndexUpdate(previous_count, {}, "forced"), None
    if active_dir is None:
        return _IndexUpdate(0, {}, "no_active_generation"), None
    if not valid_count:
        return _IndexUpdate(previous_count, {}, "invalid_passage_count"), None
    if active_manifest.get("status") != "complete":
        return _IndexUpdate(previous_count, {}, "active_generation_incomplete"), None
    for field in (
        "schema_version", "embedding_model", "model_artifact_identity", "model_registry_sha256",
        "fastembed_version", "qdrant_client_version", "dense_dimension", "passage_limits",
    ):
        if active_manifest.get(field) != manifest[field]:
            return _IndexUpdate(previous_count, {}, f"{field}_changed"), None

    try:
        if _stored_passage_count(active_dir, manifest["dense_dimension"]) != previous_count:
            return _IndexUpdate(previous_count, {}, "active_passage_count_mismatch"), None
        if _manifest_matches(
            active_manifest, signature=manifest["signature"], model_name=manifest["embedding_model"],
            file_hashes=manifest["corpus_files"],
        ):
            return _IndexUpdate(previous_count, {}), (active_dir, active_manifest)
        vectors = _load_reusable_vectors(active_dir, active_manifest)
    except CheckpointTimeoutError:
        raise
    except (
        OSError, ValueError, LookupError, TypeError, AttributeError, RuntimeError, ImportError,
        sqlite3.Error, EOFError, pickle.UnpicklingError,
    ):
        return _IndexUpdate(previous_count, {}, "active_collection_unreadable"), None
    return _IndexUpdate(previous_count, vectors), None


def _update_summary(update: _IndexUpdate, passage_count: int, reused: int, *, changed: bool) -> dict[str, Any]:
    return {
        "mode": "incremental" if update.rebuild_reason is None else "full_rebuild",
        "reused_passages": reused,
        "embedded_passages": passage_count - reused,
        "removed_passages": update.previous_count - reused,
        "changed": changed,
        "rebuild_reason": update.rebuild_reason,
    }


def _cleanup_old_generations(indexes: Path, active_generation: str) -> list[str]:
    failed: list[str] = []
    try:
        entries = list(indexes.iterdir())
    except OSError:
        return [str(indexes)]
    for generation in entries:
        if generation.name == active_generation:
            continue
        try:
            if generation.is_dir():
                shutil.rmtree(generation)
        except OSError:
            failed.append(generation.name)
    return failed


def _build_generation(
    storage: Path,
    manifest: dict[str, Any],
    corpus: Corpus,
    embedder: Any,
    batch_size: int,
    started: float,
    reset_checkpoint_timer: Callable[[], None],
    update: _IndexUpdate | None,
) -> dict[str, Any]:
    progress_path = storage / "progress.jsonl"
    stage = storage / "staging"
    stage_manifest_path = stage / "manifest.json"
    stage_manifest = _read_json(stage_manifest_path) if update is None else None
    if (
        not stage_manifest
        or stage_manifest.get("schema_version") != SCHEMA_VERSION
        or stage_manifest.get("signature") != manifest["signature"]
        or stage_manifest.get("model_artifact_identity") != manifest["model_artifact_identity"]
        or stage_manifest.get("status") not in {"building", "complete"}
    ):
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True)
        stage_manifest = manifest
        _atomic_json(stage_manifest_path, stage_manifest)

    token_count = lambda value: int(embedder.token_count(value))
    passage_count = _count_passages(corpus, token_count)
    _record_progress(
        progress_path,
        started=started,
        completed=int(stage_manifest.get("completed_passages", 0)),
        total=passage_count,
        model_stage="passage_preparation_complete",
    )
    dimension = manifest["dense_dimension"]
    if stage_manifest.get("passage_count") not in (0, passage_count):
        raise IndexNotReadyError("the staged index passage count does not match this corpus")
    stage_manifest["passage_count"] = passage_count
    stage_manifest["dense_dimension"] = dimension
    _atomic_json(stage_manifest_path, stage_manifest)

    qdrant_path = stage / "qdrant"
    client = QdrantClient(path=str(qdrant_path))
    try:
        if not client.collection_exists(COLLECTION_NAME):
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(size=dimension, distance=models.Distance.COSINE)
                },
            )
        _ensure_text_index(client)

        completed = int(stage_manifest.get("completed_passages", 0))
        if completed < 0 or completed > passage_count:
            raise IndexNotReadyError("the staged index checkpoint is outside the corpus")
        if update is None and not _checkpoint_points_match(client, corpus, token_count, completed):
            client.delete_collection(COLLECTION_NAME)
            stage_manifest["completed_passages"] = 0
            _atomic_json(stage_manifest_path, stage_manifest)
            completed = 0
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(size=dimension, distance=models.Distance.COSINE)
                },
            )
            _ensure_text_index(client)
            _record_progress(
                progress_path,
                started=started,
                completed=0,
                total=passage_count,
                model_stage="collection_reset",
            )
        # Replay only validated deterministic points beyond the checkpoint.
        rows = iter(_payloads(corpus, token_count))
        for _ in range(completed):
            try:
                next(rows)
            except StopIteration as exc:
                raise IndexNotReadyError("the staged checkpoint exceeds deterministic passage output") from exc

        start = completed
        reused = 0
        while batch := list(islice(rows, batch_size)):
            if update is not None and update.vectors:
                stored = [update.vectors.get(_passage_key(payload)) for _, payload in batch]
            else:
                stored = [None] * len(batch)
            texts = [payload[TEXT_FIELD] for (_, payload), vector in zip(batch, stored, strict=True) if vector is None]
            embedded = list(embedder.embed(texts, batch_size=batch_size, parallel=None)) if texts else []
            if len(embedded) != len(texts):
                raise RagError("the embedding model returned a different number of vectors than passages")
            new_vectors = iter(embedded)
            vectors = [next(new_vectors) if vector is None else vector for vector in stored]
            reused += len(batch) - len(embedded)
            points = []
            for (point_id, payload), vector in zip(batch, vectors, strict=True):
                try:
                    arr = np.asarray(vector, dtype=np.float64)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise RagError("embedding vector cannot be converted to float64") from exc
                if arr.ndim != 1 or arr.shape[0] != dimension:
                    raise RagError(f"embedding vector must have {dimension} values in one dimension")
                if not np.isfinite(arr).all():
                    raise RagError("embedding vector contains non-finite values")
                points.append(models.PointStruct(
                    id=point_id,
                    vector={DENSE_VECTOR_NAME: arr.tolist()},
                    payload=payload,
                ))
            client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
            start += len(batch)
            stage_manifest["completed_passages"] = start
            _atomic_json(stage_manifest_path, stage_manifest)
            reset_checkpoint_timer()
            _record_progress(
                progress_path,
                started=started,
                completed=start,
                total=passage_count,
                model_stage="embedding",
            )
            _sd_notify("WATCHDOG=1")
        if start != passage_count:
            raise IndexNotReadyError("the deterministic passage count changed during indexing")
        if _collection_count(client) != passage_count:
            raise IndexNotReadyError("staged Qdrant point count does not match the completed manifest")
        summary = _update_summary(update, passage_count, reused, changed=True) if update else {}
        if update is not None and update.rebuild_reason is None:
            stage_manifest["incremental_update"] = summary
        stage_manifest["status"] = "complete"
        stage_manifest["completed_passages"] = passage_count
        _atomic_json(stage_manifest_path, stage_manifest)
    finally:
        client.close()

    generation = f"{manifest['signature'][:16]}-{uuid.uuid4().hex[:12]}"
    indexes = storage / "indexes"
    indexes.mkdir(parents=True, exist_ok=True)
    generation_dir = indexes / generation
    _rebuild_fast_index(stage, stage_manifest, require_sidecar=update is not None)
    os.replace(stage, generation_dir)
    _atomic_json(storage / "current.json", {"generation": generation})
    failed = _cleanup_old_generations(indexes, generation)
    if failed:
        summary = {**summary, "cleanup_failed_generations": failed}
    _record_progress(
        progress_path,
        started=started,
        completed=passage_count,
        total=passage_count,
        model_stage="published",
    )
    return {**stage_manifest, **summary} if summary else stage_manifest


def _validate_current_index(
    repo_root: Path,
    storage: Path,
    model_name: str,
    model_artifact_identity: dict[str, Any],
    *,
    dataset_dir: Path | str | None = None,
    embedder: Any | None = None,
) -> tuple[Path, dict[str, Any], Corpus]:
    active = _current(storage)
    if active is None:
        raise IndexNotReadyError("no completed index exists; run python -m nextlab_rag index")
    generation_dir, manifest = active
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise IndexNotReadyError("active index uses an old payload schema; run index")
    if manifest.get("status") != "complete":
        raise IndexNotReadyError("the active index is partial; run python -m nextlab_rag index")
    if manifest.get("embedding_model") != model_name:
        raise IndexNotReadyError(
            f"index model mismatch: active index uses {manifest.get('embedding_model')!r}, requested {model_name!r}"
        )
    if manifest.get("model_artifact_identity") != model_artifact_identity:
        raise IndexNotReadyError("active index model artifact changed; run index")
    qdrant_version = version("qdrant-client")
    fastembed_version, registry_hash = _resolve_model_metadata(model_name, embedder)
    if manifest.get("qdrant_client_version") != qdrant_version or manifest.get("fastembed_version") != fastembed_version:
        raise IndexNotReadyError("the active index uses different library versions; re-run index")

    dataset = Path(dataset_dir).resolve() if dataset_dir else repo_root / "dataset"
    identity_json = json.dumps(model_artifact_identity, sort_keys=True, separators=(",", ":"))
    key = (
        str(repo_root),
        str(storage),
        str(dataset),
        model_name,
        generation_dir.name,
        _corpus_files_signature(dataset),
        hashlib.sha256(identity_json.encode()).hexdigest(),
    )
    with _CACHE_LOCK:
        cached = _VALIDATED_INDEX_CACHE.get(key)
    corpus = cached[2] if cached is not None else _load_corpus(dataset)
    signature = _signature(
        corpus.file_hashes,
        model_name,
        qdrant_version,
        fastembed_version,
        registry_hash,
        model_artifact_identity,
    )
    if manifest.get("corpus_files") != corpus.file_hashes or manifest.get("signature") != signature:
        raise IndexNotReadyError("the active index is stale for the current corpus or package versions; run index")
    validated = generation_dir, manifest, corpus
    with _CACHE_LOCK:
        _VALIDATED_INDEX_CACHE[key] = validated
        if len(_VALIDATED_INDEX_CACHE) > 4:
            del _VALIDATED_INDEX_CACHE[next(iter(_VALIDATED_INDEX_CACHE))]
    return validated


_RERANKERS: dict[tuple[str, str], Any] = {}


def _weighted_rrf(
    dense: list[Any],
    text: list[Any],
    *,
    dense_weight: float = 1.0,
    text_weight: float = 1.0,
    rrf_k: int = 2,
    depth: int = 200,
) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for weight, points in ((dense_weight, dense), (text_weight, text)):
        for rank, point in enumerate(points, 1):
            payload = point.payload or {}
            chunk_id = payload.get("chunk_id")
            if not isinstance(chunk_id, str):
                continue
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (rrf_k + rank)
            payloads.setdefault(chunk_id, payload)
    ordered = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)[:depth]
    return [
        {**payloads[chunk_id], "score": scores[chunk_id]}
        for chunk_id in ordered
    ]


def _round_doc_len(length: int) -> int:
    lost_bits = max(length.bit_length() - _DOC_LEN_BITS, 0)
    step = 1 << lost_bits
    return (length // step) * step


def _validate_retrieval_mode(mode: str) -> None:
    if mode not in RETRIEVAL_MODES:
        raise ValueError("retrieval_mode must be 'hybrid', 'dense', or 'bm25'")


class _FastHybridIndex:
    def __init__(self, vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        self.vectors = vectors
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        self.vectors /= np.where(norms != 0.0, norms, EPSILON)
        self.payloads = payloads
        self.num_docs = len(payloads)
        doc_lens = np.zeros(self.num_docs, dtype=np.int32)
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for index, payload in enumerate(payloads):
            tokens = [match.lower() for match in _TOKEN_RE.findall(payload.get(TEXT_FIELD, ""))]
            doc_lens[index] = _round_doc_len(len(tokens))
            for term, count in Counter(tokens).items():
                indices, frequencies = postings.setdefault(term, ([], []))
                indices.append(index)
                frequencies.append(count)
        self.postings = {
            term: (np.array(indices, dtype=np.int32), np.array(frequencies, dtype=np.float64))
            for term, (indices, frequencies) in postings.items()
        }
        # Qdrant excludes passages without tokens from its BM25 statistics.
        text_doc_lens = doc_lens[doc_lens != 0]
        self.num_text_docs = len(text_doc_lens)
        avg_doc_len = float(text_doc_lens.mean()) if self.num_text_docs else 1.0
        self.doc_norms = _BM25_K1 * (1.0 - _BM25_B + _BM25_B * doc_lens / avg_doc_len)

    def _dense_scores(self, query_vector: Any) -> np.ndarray:
        query = np.asarray(query_vector, dtype=np.float64)
        if np.isnan(query).any():
            raise ValueError("Query vector must not contain NaN")
        norm = np.linalg.norm(query)
        query = query / (norm if norm != 0.0 else EPSILON)
        return np.dot(self.vectors, query)

    def _dense_top(self, query_vector: Any, depth: int) -> np.ndarray:
        return np.argsort(self._dense_scores(query_vector))[::-1][:depth]

    def _dense_top_scored(self, query_vector: Any, depth: int) -> list[tuple[int, float]]:
        scores = self._dense_scores(query_vector)
        return [(int(index), float(scores[index])) for index in np.argsort(scores)[::-1][:depth]]

    def _text_scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.num_docs, dtype=np.float64)
        terms = {match.lower() for match in _TOKEN_RE.findall(query)}
        for term in terms:
            posting = self.postings.get(term)
            if posting is None:
                continue
            indices, tf = posting
            df = len(indices)
            idf = math.log((self.num_text_docs - df + 0.5) / (df + 0.5) + 1.0)
            scores[indices] += idf * tf * (_BM25_K1 + 1.0) / (tf + self.doc_norms[indices])
        return scores

    @staticmethod
    def _rank_text_scores(scores: np.ndarray, depth: int) -> np.ndarray:
        matches = np.flatnonzero(scores)
        return matches[np.lexsort((matches, -scores[matches]))[:depth]]

    def _text_top(self, query: str, depth: int) -> np.ndarray:
        return self._rank_text_scores(self._text_scores(query), depth)

    def _text_top_scored(self, query: str, depth: int) -> list[tuple[int, float]]:
        scores = self._text_scores(query)
        return [(int(index), float(scores[index])) for index in self._rank_text_scores(scores, depth)]

    def search(
        self, query_vector: Any, bm25_query: str, candidate_limit: int, *, mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        _validate_retrieval_mode(mode)
        depth = min(candidate_limit, self.num_docs)
        if depth <= 0:
            return []
        if mode != "hybrid":
            ranked = (
                self._dense_top_scored(query_vector, self.num_docs)
                if mode == "dense" else self._text_top_scored(bm25_query, self.num_docs)
            )
            hits = {}
            for index, score in ranked:
                payload = self.payloads[index]
                chunk_id = payload.get("chunk_id")
                if isinstance(chunk_id, str) and chunk_id not in hits:
                    hits[chunk_id] = {**payload, "score": score}
                    if len(hits) == depth:
                        break
            return list(hits.values())
        dense = [SimpleNamespace(payload=self.payloads[index]) for index in self._dense_top(query_vector, depth)]
        text = [SimpleNamespace(payload=self.payloads[index]) for index in self._text_top(bm25_query, depth)]
        return _weighted_rrf(dense, text, dense_weight=1.0, text_weight=1.0, rrf_k=2, depth=depth)


_FAST_INDEX_FILENAME = "fast_index_v1"
_FAST_INDEX_VERSION = 2
_QdrantStat = tuple[int, int, int]
_FAST_INDEX_CACHE: dict[tuple[str, str, _QdrantStat], _FastHybridIndex] = {}


def _qdrant_database(generation_dir: Path) -> Path:
    return generation_dir / "qdrant" / "collection" / COLLECTION_NAME / "storage.sqlite"


def _read_qdrant_point_count(generation_dir: Path) -> int:
    uri = _qdrant_database(generation_dir).as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        return connection.execute("SELECT count(*) FROM points").fetchone()[0]


def _recover_passage_count(generation_dir: Path | None) -> int:
    if generation_dir is not None:
        with suppress(OSError, sqlite3.Error):
            return _read_qdrant_point_count(generation_dir)
    return 0


def _stored_passage_count(generation_dir: Path, dimension: int) -> int:
    # Opening local Qdrant can write lock files and migrate persisted points.
    metadata = _read_json(generation_dir / "qdrant" / "meta.json")
    if metadata is None:
        raise IndexNotReadyError("the active Qdrant metadata is missing")
    config = models.CreateCollection(**metadata["collections"][COLLECTION_NAME])
    params = config.vectors.get(DENSE_VECTOR_NAME) if isinstance(config.vectors, dict) else None
    if params is None or params.size != dimension or params.distance != models.Distance.COSINE:
        raise IndexNotReadyError("the active Qdrant collection has an incompatible vector configuration")
    return _read_qdrant_point_count(generation_dir)


def _qdrant_stat(generation_dir: Path) -> _QdrantStat | None:
    try:
        stat = _qdrant_database(generation_dir).stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _sidecar_content_sha256(payloads: list[dict[str, Any]], vectors: np.ndarray) -> str:
    encoded = json.dumps(payloads, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(encoded)
    digest.update(np.ascontiguousarray(vectors, dtype="<f8").tobytes())
    return digest.hexdigest()


def _read_fast_sidecar_data(
    generation_dir: Path, manifest: dict[str, Any], qdrant_stat: _QdrantStat | None,
    *, require_checksum: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]] | None:
    if qdrant_stat is None:
        return None
    try:
        metadata = _read_json(generation_dir / f"{_FAST_INDEX_FILENAME}.json")
        count = manifest["passage_count"]
        if (
            metadata is None
            or metadata.get("version") != _FAST_INDEX_VERSION
            or metadata.get("signature") != manifest["signature"]
            or metadata.get("passage_count") != count
            or metadata.get("qdrant_stat") != list(qdrant_stat)
        ):
            return None
        checksum = metadata.get("content_sha256")
        if (require_checksum or "content_sha256" in metadata) and not isinstance(checksum, str):
            return None
        payloads = metadata.get("payloads")
        if not isinstance(payloads, list) or len(payloads) != count or not all(
            isinstance(payload, dict) and isinstance(payload.get(TEXT_FIELD), str) for payload in payloads
        ):
            return None
        with np.load(generation_dir / f"{_FAST_INDEX_FILENAME}.npz", allow_pickle=False) as arrays:
            vectors = arrays["vectors"]
            residual = arrays["residual"]
            precision_indices = arrays["precision_indices"]
            precision_values = arrays["precision_values"]
        if (
            vectors.dtype != np.float32
            or vectors.shape != (count, manifest["dense_dimension"])
            or residual.dtype != np.float32
            or residual.shape != vectors.shape
            or precision_indices.dtype != np.int64
            or precision_indices.ndim != 1
            or precision_values.dtype != np.float64
            or precision_values.shape != precision_indices.shape
            or np.any((precision_indices < 0) | (precision_indices >= vectors.size))
        ):
            return None
        restored = vectors.astype(np.float64)
        np.add(restored, residual, out=restored, where=residual != 0)
        restored.flat[precision_indices] = precision_values
        if checksum is not None and checksum != _sidecar_content_sha256(payloads, restored):
            return None
    except CheckpointTimeoutError:
        raise
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, EOFError, BadZipFile, zlib.error):
        return None
    return (restored, payloads) if np.isfinite(restored).all() else None


def _read_fast_sidecar(
    generation_dir: Path, manifest: dict[str, Any], qdrant_stat: _QdrantStat | None
) -> _FastHybridIndex | None:
    data = _read_fast_sidecar_data(generation_dir, manifest, qdrant_stat)
    return _FastHybridIndex(*data) if data is not None else None


def _write_fast_sidecar(
    generation_dir: Path, manifest: dict[str, Any], vectors: np.ndarray,
    payloads: list[dict[str, Any]], qdrant_stat: _QdrantStat | None,
    *, required: bool = False,
) -> None:
    vectors_path = generation_dir / f"{_FAST_INDEX_FILENAME}.npz"
    temporary = vectors_path.with_suffix(".npz.tmp")
    try:
        with temporary.open("wb") as stream:
            compact = vectors.astype(np.float32)
            residual = (vectors - compact).astype(np.float32)
            # Two float32 values can still lose the lowest bits of a float64 value.
            precision_indices = np.flatnonzero(vectors != compact.astype(np.float64) + residual)
            np.savez_compressed(
                stream,
                vectors=compact,
                residual=residual,
                precision_indices=precision_indices.astype(np.int64, copy=False),
                precision_values=vectors.flat[precision_indices],
            )
        os.replace(temporary, vectors_path)
        _atomic_json(generation_dir / f"{_FAST_INDEX_FILENAME}.json", {
            "version": _FAST_INDEX_VERSION,
            "signature": manifest["signature"],
            "passage_count": len(payloads),
            "qdrant_stat": qdrant_stat,
            "payloads": payloads,
            "content_sha256": _sidecar_content_sha256(payloads, vectors),
        })
    except OSError:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
        if required:
            raise


@contextmanager
def _qdrant_copy(qdrant_dir: Path) -> Iterator[QdrantClient]:
    with tempfile.TemporaryDirectory() as temp_dir:
        copy_dir = Path(temp_dir) / "qdrant"
        shutil.copytree(qdrant_dir, copy_dir)
        copy_dir.chmod(0o700)
        for path in copy_dir.rglob("*"):
            path.chmod(0o700 if path.is_dir() else 0o600)
        with closing(QdrantClient(path=str(copy_dir))) as client:
            yield client


def _read_qdrant_passages(
    client: QdrantClient, manifest: dict[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    count = _collection_count(client)
    if count != manifest.get("passage_count"):
        raise IndexNotReadyError("the active collection is partial or contains stale points; run index")
    dimension = manifest["dense_dimension"]
    vectors = np.empty((count, dimension), dtype=np.float64)
    payloads: list[dict[str, Any]] = [{}] * count
    local = client._client
    assert isinstance(local, QdrantLocal)
    # Scroll returns point ID order. Qdrant scores in its persisted row order.
    row_indices = local.collections[COLLECTION_NAME].ids
    offset = None
    while count:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME, limit=1024, offset=offset, with_payload=True, with_vectors=True,
        )
        for point in points:
            vector = point.vector.get(DENSE_VECTOR_NAME) if isinstance(point.vector, dict) else None
            if not isinstance(vector, list) or len(vector) != dimension:
                raise IndexNotReadyError("an active passage is missing its dense vector; run index")
            row = row_indices[point.id]
            vectors[row] = vector
            payloads[row] = point.payload or {}
        if offset is None:
            break
    return vectors, payloads


def _reusable_vectors(vectors: np.ndarray, payloads: list[dict[str, Any]]) -> dict[_PassageKey, np.ndarray]:
    result = {_passage_key(payload): vector for payload, vector in zip(payloads, vectors, strict=True)}
    if len(result) != len(payloads):
        raise IndexNotReadyError("the active collection has duplicate passages")
    return result


def _load_reusable_vectors(generation_dir: Path, manifest: dict[str, Any]) -> dict[_PassageKey, np.ndarray]:
    data = _read_fast_sidecar_data(generation_dir, manifest, _qdrant_stat(generation_dir), require_checksum=True)
    if data is not None:
        try:
            return _reusable_vectors(*data)
        except (KeyError, IndexNotReadyError):
            pass
    # Use a copy so Qdrant can open its writable lock without changing the active generation.
    with _qdrant_copy(generation_dir / "qdrant") as client:
        vectors, payloads = _read_qdrant_passages(client, manifest)
    if not np.isfinite(vectors).all():
        raise IndexNotReadyError("an active passage contains a non-finite dense vector")
    return _reusable_vectors(vectors, payloads)


def _rebuild_fast_index(
    generation_dir: Path, manifest: dict[str, Any], *, require_sidecar: bool = False,
) -> tuple[_FastHybridIndex, _QdrantStat | None]:
    qdrant_dir = generation_dir / "qdrant"
    try:
        client = QdrantClient(path=str(qdrant_dir))
    except OSError:
        # Local Qdrant needs a writable lock even when the collection is only read.
        with _qdrant_copy(qdrant_dir) as client:
            vectors, payloads = _read_qdrant_passages(client, manifest)
    else:
        with closing(client):
            vectors, payloads = _read_qdrant_passages(client, manifest)
    if not np.isfinite(vectors).all():
        raise IndexNotReadyError("staged collection contains non-finite dense vectors")
    qdrant_stat = _qdrant_stat(generation_dir)
    _write_fast_sidecar(generation_dir, manifest, vectors, payloads, qdrant_stat, required=require_sidecar)
    return _FastHybridIndex(vectors, payloads), qdrant_stat


def _load_fast_index(generation_dir: Path, manifest: dict[str, Any]) -> _FastHybridIndex:
    path = str(generation_dir.resolve())
    signature = manifest["signature"]
    qdrant_stat = _qdrant_stat(generation_dir)
    if qdrant_stat is not None:
        with _CACHE_LOCK:
            cached = _FAST_INDEX_CACHE.get((path, signature, qdrant_stat))
        if cached is not None and cached.num_docs == manifest.get("passage_count"):
            return cached
    index = _read_fast_sidecar(generation_dir, manifest, qdrant_stat)
    if index is None:
        index, qdrant_stat = _rebuild_fast_index(generation_dir, manifest)
    if qdrant_stat is not None:
        with _CACHE_LOCK:
            _FAST_INDEX_CACHE[(path, signature, qdrant_stat)] = index
            if len(_FAST_INDEX_CACHE) > 2:
                del _FAST_INDEX_CACHE[next(iter(_FAST_INDEX_CACHE))]
    return index


def warm_search_index(
    repo_root: Path | str,
    *,
    dataset_dir: Path | str | None = None,
    rag_dir: Path | str | None = None,
    model_name: str = EMBEDDING_MODEL,
    embedder: Any | None = None,
    retrieval_mode: str = "hybrid",
) -> Any:
    """Load the active search index and warm the embedder for vector search."""
    _validate_retrieval_mode(retrieval_mode)
    root = Path(repo_root).resolve()
    storage = Path(rag_dir).resolve() if rag_dir else root / ".rag"
    with _index_lock(storage):
        if embedder is None:
            embedder = _load_embedder(model_name, storage / "cache")
        identity = _model_artifact_identity(model_name, embedder)
        generation_dir, manifest, _ = _validate_current_index(
            root, storage, model_name, identity, dataset_dir=dataset_dir, embedder=embedder,
        )
        _load_fast_index(generation_dir, manifest)
        if retrieval_mode != "bm25":
            next(iter(embedder.query_embed("warmup")))
    return embedder


def _make_reranker(model_name: str, cache_dir: Path) -> Any:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name, cache_dir=str(cache_dir), threads=4)


def _load_reranker(model_name: str, cache_dir: Path) -> Any:
    key = (model_name, str(cache_dir))
    if key not in _RERANKERS:
        _RERANKERS[key] = _make_reranker(model_name, cache_dir)
    return _RERANKERS[key]


def _rerank_candidates(
    question: str, pool: list[dict[str, Any]], reranker: Any,
) -> list[dict[str, Any]]:
    if not pool:
        return []
    texts = [candidate.get(TEXT_FIELD, "") for candidate in pool]
    if hasattr(reranker, "rerank"):
        try:
            scores = reranker.rerank(question, texts, batch_size=16)
        except TypeError:
            scores = reranker.rerank(question, texts)
    elif callable(reranker):
        scores = reranker(question, texts)
    else:
        raise RagError("the injected reranker must be callable or expose rerank()")
    scores = list(scores)
    if len(scores) != len(pool):
        raise RagError("the reranker returned a different number of scores than candidates")
    scored = [{**candidate, "rerank_score": float(score)} for candidate, score in zip(pool, scores)]
    return sorted(scored, key=lambda candidate: candidate["rerank_score"], reverse=True)


def _select_hits(
    candidates: list[dict[str, Any]], limit: int, max_per_doc: int,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    per_doc: dict[str, int] = {}
    for candidate in candidates:
        if len(selected) >= limit:
            break
        doc_id = candidate.get("doc_id")
        if not isinstance(doc_id, str):
            continue
        if max_per_doc and per_doc.get(doc_id, 0) >= max_per_doc:
            continue
        per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
        selected.append(candidate)
    return selected


def search_corpus(
    question: str,
    repo_root: Path | str,
    *,
    dataset_dir: Path | str | None = None,
    rag_dir: Path | str | None = None,
    model_name: str = EMBEDDING_MODEL,
    embedder: Any | None = None,
    limit: int = 5,
    rerank: bool = False,
    rerank_model: str | None = None,
    candidate_limit: int = 200,
    rerank_limit: int = 50,
    max_per_doc: int = 0,
    text_query: str | None = None,
    retrieval_mode: str = "hybrid",
    reranker: Any | None = None,
) -> list[dict[str, Any]]:
    """Search by dense vectors and BM25, fuse with weighted RRF, then optionally rerank.

    ``text_query`` overrides the BM25 query only. The dense query stays
    ``question``. This lets callers expand acronyms for keyword search without
    changing the embedding.
    """
    if not question.strip():
        raise ValueError("question must not be empty")
    if limit < 1 or limit > 50:
        raise ValueError("limit must be between 1 and 50")
    if candidate_limit < limit:
        raise ValueError("candidate_limit must be at least limit")
    _validate_retrieval_mode(retrieval_mode)
    bm25_query = text_query.strip() if text_query and text_query.strip() else question
    root = Path(repo_root).resolve()
    storage = Path(rag_dir).resolve() if rag_dir else root / ".rag"
    with _index_lock(storage):
        if embedder is None:
            embedder = _load_embedder(model_name, storage / "cache")
        model_artifact_identity = _model_artifact_identity(model_name, embedder)
        generation_dir, manifest, corpus = _validate_current_index(
            root,
            storage,
            model_name,
            model_artifact_identity,
            dataset_dir=dataset_dir,
            embedder=embedder,
        )
        query_vector = None if retrieval_mode == "bm25" else next(iter(embedder.query_embed(question)))
        index = _load_fast_index(generation_dir, manifest)
        if not index.num_docs:
            return []
        candidates = index.search(query_vector, bm25_query, candidate_limit, mode=retrieval_mode)
        if rerank and candidates:
            pool = candidates[:rerank_limit]
            if not pool:
                return []
            if reranker is None:
                reranker_name = rerank_model or "BAAI/bge-reranker-v2-m3-int8"
                reranker = _load_reranker(reranker_name, storage / "cache")
            candidates = _rerank_candidates(question, pool, reranker)

        hits: list[dict[str, Any]] = []
        for payload in _select_hits(candidates, limit, max_per_doc):
            chunk_id = payload.get("chunk_id")
            doc_id = payload.get("doc_id")
            if not isinstance(chunk_id, str) or not isinstance(doc_id, str):
                raise IndexNotReadyError("an active passage is missing its corpus join keys; run index")
            chunk = corpus.chunks_by_id.get(chunk_id)
            document = corpus.documents.get(doc_id)
            provenance = corpus.provenance.get(doc_id)
            if chunk is None or chunk.get("doc_id") != doc_id or document is None or provenance is None:
                raise IndexNotReadyError("an active passage has no matching corpus metadata; run index")
            raw_correction_ids = payload.get("review_correction_ids", [])
            if not isinstance(raw_correction_ids, list) or not all(
                isinstance(correction_id, str) for correction_id in raw_correction_ids
            ):
                raise IndexNotReadyError("an active passage has invalid correction references; run index")
            correction_rows: list[dict[str, Any]] = []
            for correction_id in raw_correction_ids:
                correction = corpus.corrections.get(correction_id)
                if correction is None:
                    raise IndexNotReadyError("an active passage references missing corrections; run index")
                correction_rows.append(correction)
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "passage_text": payload.get(TEXT_FIELD, ""),
                    "passage_start_char": payload.get("passage_start_char", 0),
                    "passage_end_char": payload.get("passage_end_char", 0),
                    "score": payload.get("score", 0.0),
                    "rerank_score": payload.get("rerank_score"),
                    "chunk": chunk,
                    "document": document,
                    "provenance": provenance,
                    "review_correction_ids": raw_correction_ids,
                    "review_corrections": correction_rows,
                    "review_uncertainties": corpus.uncertainties_by_doc.get(doc_id, []),
                }
            )
        # Keep callers from mutating metadata retained by either process cache.
        return deepcopy(hits)
