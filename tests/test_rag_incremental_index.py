from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient

from nextlab.cli import main
from nextlab.config import write_jsonl
from nextlab.rag import RagConfig, RagPipeline, cli, interfaces
from nextlab.rag.adapters import HashingEmbedder
from nextlab_rag import chat, search_corpus, update_index

_INDIGO = "Indigo River opened in Tempe."
_ASTRONOMY = "The telescope guide describes star maps."
_ARCHIVE = "The museum archive holds old city maps."
_GREENHOUSE = "The greenhouse grows fragrant jasmine."
_PLANETARIUM = "The planetarium exhibits lunar meteorites."
_ROWS = {"indigo": _INDIGO, "astronomy": _ASTRONOMY, "archive": _ARCHIVE}


class CountingEmbedder(HashingEmbedder):
    def __init__(self, dim: int = 96) -> None:
        super().__init__(dim)
        self.calls: list[list[str]] = []
        self.fail_on_call: int | None = None

    def embed(
        self, texts: Iterable[str], batch_size: int = 32, parallel: int | None = None,
    ) -> Iterator[np.ndarray]:
        batch = list(texts)
        self.calls.append(batch)
        if self.fail_on_call == len(self.calls):
            raise RuntimeError("simulated embedding failure")
        for vector in super().embed(batch, batch_size, parallel):
            # A non-unit float64 vector detects normalization and precision loss during reuse.
            vector = vector.astype(np.float64) * np.pi
            vector[0] = -0.0
            yield vector


def _write_dataset(path: Path, texts: dict[str, str]) -> None:
    documents = [{"doc_id": name, "text": text} for name, text in texts.items()]
    write_jsonl(path / "documents.jsonl", documents)
    write_jsonl(path / "provenance.jsonl", [{"doc_id": name} for name in texts])
    write_jsonl(path / "chunks.jsonl", [{**row, "chunk_id": row["doc_id"]} for row in documents])
    write_jsonl(path / "review/correction-ledger.jsonl", [])


def _pipeline(tmp_path: Path, embedder: CountingEmbedder) -> RagPipeline:
    return RagPipeline(
        RagConfig(repo_root=tmp_path, dataset_dir=tmp_path / "export", rag_dir=tmp_path / "index",
                  embedder="hashing", embedding_dim=embedder.embedding_size),
        embedder=embedder,
    )


@pytest.fixture
def indexed(tmp_path: Path) -> tuple[RagPipeline, CountingEmbedder]:
    embedder = CountingEmbedder()
    pipeline = _pipeline(tmp_path, embedder)
    _write_dataset(pipeline.dataset_dir, _ROWS)
    assert pipeline.build_index()["passage_count"] == 3
    assert embedder.calls == [list(_ROWS.values())]
    embedder.calls.clear()
    return pipeline, embedder


def _generation(pipeline: RagPipeline) -> Path:
    pointer = json.loads((pipeline.rag_dir / "current.json").read_bytes())
    return pipeline.rag_dir / "indexes" / pointer["generation"]


def _snapshot(directory: Path) -> dict[Path, tuple[bytes, int]]:
    return {
        path.relative_to(directory): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in directory.rglob("*") if path.is_file()
    }


def _stored_vectors(pipeline: RagPipeline) -> dict[str, list[float]]:
    with closing(QdrantClient(path=str(_generation(pipeline) / "qdrant"))) as client:
        points, _ = client.scroll("nextlab_rag", with_vectors=True)
    return {point.payload["chunk_id"]: point.vector["dense"] for point in points}


def _assert_update(result, reused: int, embedded: int, removed: int, *, mode="incremental", changed=True):
    assert result["mode"] == mode
    assert result["reused_passages"] == reused
    assert result["embedded_passages"] == embedded
    assert result["removed_passages"] == removed
    assert result["changed"] is changed
    assert (result["rebuild_reason"] is None) == (mode == "incremental")
    assert result["status"] == "complete"
    assert result["passage_count"] == result["completed_passages"] == reused + embedded


def test_noop_does_not_embed_or_write(indexed) -> None:
    pipeline, embedder = indexed
    before = _snapshot(pipeline.rag_dir)
    _assert_update(pipeline.update_index(), 3, 0, 0, changed=False)
    assert embedder.calls == []
    assert _snapshot(pipeline.rag_dir) == before


def test_add_document_reuses_exact_vectors_and_updates_search(indexed) -> None:
    pipeline, embedder = indexed
    previous = _generation(pipeline)
    before = _stored_vectors(pipeline)
    _write_dataset(pipeline.dataset_dir, {**_ROWS, "greenhouse": _GREENHOUSE})

    result = pipeline.update_index()
    _assert_update(result, 3, 1, 0)
    assert embedder.calls == [[_GREENHOUSE]]
    assert not previous.exists()
    assert result["incremental_update"]["reused_passages"] == 3
    after = _stored_vectors(pipeline)
    for name, vector in before.items():
        assert np.asarray(after[name]).tobytes() == np.asarray(vector).tobytes()
    for mode in interfaces.RETRIEVAL_MODES:
        assert pipeline.search(_GREENHOUSE, retrieval_mode=mode)[0]["chunk_id"] == "greenhouse"


def test_modify_chunk_replaces_old_text(indexed) -> None:
    pipeline, embedder = indexed
    write_jsonl(pipeline.dataset_dir / "chunks.jsonl", [
        {"chunk_id": name, "doc_id": name, "text": _PLANETARIUM if name == "astronomy" else text}
        for name, text in _ROWS.items()
    ])

    _assert_update(pipeline.update_index(), 2, 1, 1)
    assert embedder.calls == [[_PLANETARIUM]]
    assert pipeline.search("telescope", retrieval_mode="bm25") == []
    for mode in interfaces.RETRIEVAL_MODES:
        hit = pipeline.search(_PLANETARIUM, retrieval_mode=mode)[0]
        assert hit["chunk_id"] == "astronomy"
        assert hit["passage_text"] == _PLANETARIUM


@pytest.mark.parametrize("delete_all", [False, True])
def test_delete_chunks_without_embedding(indexed, delete_all: bool) -> None:
    pipeline, embedder = indexed
    remaining = {} if delete_all else {"indigo": _INDIGO, "archive": _ARCHIVE}
    write_jsonl(pipeline.dataset_dir / "chunks.jsonl", [
        {"doc_id": name, "chunk_id": name, "text": text} for name, text in remaining.items()
    ])

    _assert_update(pipeline.update_index(), len(remaining), 0, 3 - len(remaining))
    assert embedder.calls == []
    assert pipeline.search("telescope", retrieval_mode="bm25") == []
    assert set(_stored_vectors(pipeline)) == set(remaining)
    _assert_update(pipeline.update_index(), len(remaining), 0, 0, changed=False)


def test_mixed_update_reuses_only_the_unchanged_passage(indexed) -> None:
    pipeline, embedder = indexed
    _write_dataset(pipeline.dataset_dir, {"indigo": _INDIGO, "astronomy": _PLANETARIUM, "greenhouse": _GREENHOUSE})

    _assert_update(pipeline.update_index(batch_size=2), 1, 2, 2)
    assert embedder.calls == [[_PLANETARIUM], [_GREENHOUSE]]
    assert set(_stored_vectors(pipeline)) == {"indigo", "astronomy", "greenhouse"}


def test_correction_references_are_part_of_reuse_key(indexed) -> None:
    pipeline, embedder = indexed
    write_jsonl(pipeline.dataset_dir / "review/correction-ledger.jsonl", [{"correction_id": "C001"}])
    write_jsonl(pipeline.dataset_dir / "provenance.jsonl", [
        {"doc_id": name, "review_correction_ids": ["C001"] if name == "indigo" else []} for name in _ROWS
    ])

    _assert_update(pipeline.update_index(), 2, 1, 1)
    assert embedder.calls == [[_INDIGO]]
    assert pipeline.search("Indigo", retrieval_mode="bm25")[0]["review_correction_ids"] == ["C001"]


@pytest.mark.parametrize("damage", ["missing_json", "corrupt_npz", "invalid_payload"])
def test_sidecar_falls_back_to_active_qdrant(indexed, damage: str) -> None:
    pipeline, embedder = indexed
    before = _stored_vectors(pipeline)
    generation = _generation(pipeline)
    metadata = generation / "fast_index_v1.json"
    if damage == "missing_json":
        metadata.unlink()
    elif damage == "corrupt_npz":
        (generation / "fast_index_v1.npz").write_bytes(b"invalid archive")
    else:
        sidecar = json.loads(metadata.read_bytes())
        del sidecar["payloads"][0]["passage_start_char"]
        metadata.write_text(json.dumps(sidecar), encoding="utf-8")
    # Change the corpus fingerprint without changing any passage.
    write_jsonl(pipeline.dataset_dir / "provenance.jsonl", [{"doc_id": name, "reviewed": True} for name in _ROWS])

    _assert_update(pipeline.update_index(), 3, 0, 0)
    assert embedder.calls == []
    assert _stored_vectors(pipeline) == before


def test_initial_update_builds_without_an_active_generation(tmp_path: Path) -> None:
    embedder = CountingEmbedder()
    pipeline = _pipeline(tmp_path, embedder)
    _write_dataset(pipeline.dataset_dir, _ROWS)
    result = update_index(
        pipeline.repo_root, dataset_dir=pipeline.dataset_dir, rag_dir=pipeline.rag_dir,
        model_name=embedder.model_name, embedder=embedder,
    )
    _assert_update(result, 0, 3, 0, mode="full_rebuild")
    assert embedder.calls == [list(_ROWS.values())]


@pytest.mark.parametrize("change", ["model", "dimension", "artifact", "force", "corrupt_collection"])
def test_rebuilds_when_the_active_generation_cannot_be_reused(indexed, change: str) -> None:
    pipeline, embedder = indexed
    force = change == "force"
    if change == "model":
        embedder.model_name = "hashing:test-model"
    elif change == "dimension":
        embedder.embedding_size += 1
    elif change == "artifact":
        embedder.artifact_identity["revision"] = "different artifact"
    elif change == "corrupt_collection":
        (_generation(pipeline) / "qdrant" / "collection" / "nextlab_rag" / "storage.sqlite").write_bytes(b"broken")

    _assert_update(pipeline.update_index(force_rebuild=force), 0, 3, 3, mode="full_rebuild")
    assert embedder.calls == [list(_ROWS.values())]
    assert pipeline.search("telescope", retrieval_mode="bm25")[0]["chunk_id"] == "astronomy"


@pytest.mark.parametrize("field, value", [
    ("schema_version", 1), ("status", "building"), ("model_registry_sha256", "old registry"),
    ("fastembed_version", "old FastEmbed"), ("qdrant_client_version", "old Qdrant"), ("passage_limits", {}),
])
def test_incompatible_manifest_prevents_reuse_with_the_same_corpus(indexed, field: str, value) -> None:
    pipeline, embedder = indexed
    path = _generation(pipeline) / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest[field] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")

    _assert_update(pipeline.update_index(), 0, 3, 3, mode="full_rebuild")
    assert embedder.calls == [list(_ROWS.values())]


def test_failed_update_leaves_previous_generation_searchable(indexed, tmp_path: Path) -> None:
    pipeline, embedder = indexed
    generation = _generation(pipeline)
    before = _snapshot(generation)
    pointer = pipeline.rag_dir / "current.json"
    previous_pointer = pointer.read_bytes(), pointer.stat().st_mtime_ns
    previous_dataset = tmp_path / "previous-export"
    _write_dataset(previous_dataset, _ROWS)
    _write_dataset(pipeline.dataset_dir, {**_ROWS, "greenhouse": _GREENHOUSE, "planetarium": _PLANETARIUM})
    embedder.fail_on_call = 2

    with pytest.raises(RuntimeError, match="simulated embedding failure"):
        pipeline.update_index(batch_size=1)
    assert embedder.calls == [[_GREENHOUSE], [_PLANETARIUM]]
    assert (pointer.read_bytes(), pointer.stat().st_mtime_ns) == previous_pointer
    assert _snapshot(generation) == before
    hits = search_corpus(
        "telescope", pipeline.repo_root, dataset_dir=previous_dataset, rag_dir=pipeline.rag_dir,
        model_name=embedder.model_name, embedder=embedder, retrieval_mode="bm25",
    )
    assert hits[0]["chunk_id"] == "astronomy"


def test_update_cli_json_human_and_force_rebuild(indexed, capsys: pytest.CaptureFixture[str]) -> None:
    pipeline, embedder = indexed
    args = [
        "rag", "update", "--repo-root", str(pipeline.repo_root), "--dataset-dir", str(pipeline.dataset_dir),
        "--rag-dir", str(pipeline.rag_dir), "--embedder", "hashing", "--embedding-dim", str(embedder.embedding_size),
    ]
    assert main([*args, "--json"]) == 0
    _assert_update(json.loads(capsys.readouterr().out), 3, 0, 0, changed=False)

    _write_dataset(pipeline.dataset_dir, {**_ROWS, "greenhouse": _GREENHOUSE})
    assert main([*args, "--batch-size", "1"]) == 0
    assert "Updated 4 passages" in capsys.readouterr().out
    assert main(args) == 0
    assert "Index is up to date" in capsys.readouterr().out
    assert main([*args, "--force-rebuild", "--json"]) == 0
    _assert_update(json.loads(capsys.readouterr().out), 0, 4, 4, mode="full_rebuild")


@pytest.mark.parametrize("args", [["rag", "--help"], ["rag", "update", "--help"]])
def test_rag_help_uses_only_stdlib(args: list[str]) -> None:
    code = f"""
import sys
from nextlab.cli import main
try:
    main({args!r})
except SystemExit as exc:
    assert exc.code == 0
else:
    raise AssertionError('expected argparse to exit')
assert not {{'qdrant_client', 'fastembed', 'numpy', 'torch', 'transformers', 'peft', 'gradio', 'pypdf', 'yaml'}}.intersection(sys.modules)
assert 'nextlab_rag' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert "update" in result.stdout


def test_cli_choices_match_rag_interfaces() -> None:
    for name in ("BACKEND_NAMES", "EMBEDDER_NAMES", "PROMPT_STYLES", "RERANKER_NAMES", "RETRIEVAL_MODES"):
        assert getattr(cli, name) == getattr(interfaces, name)
    assert cli.VALID_MODES == chat.VALID_MODES
    assert cli.VALID_RAG_STYLES == chat.VALID_RAG_STYLES
