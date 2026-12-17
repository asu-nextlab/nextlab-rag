import hashlib
import json
import os
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from stat import S_IMODE

import pytest

from nextlab.config import read_jsonl, write_json, write_jsonl
from nextlab.data import DataConfig, DataPipeline, RawDocument, verify_dataset
from nextlab.data import updates
from nextlab.data.cli import main


@pytest.fixture
def pipeline(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_jsonl(raw / "documents.jsonl", [
        {"doc_id": "alpha", "canonical_url": "local://alpha", "title": "Alpha", "text": "A" * 215},
        {"doc_id": "beta", "canonical_url": "local://beta", "title": "Beta", "text": "Beta text."},
    ])
    output = tmp_path / "output"
    pipeline = DataPipeline(DataConfig(
        input_dir=raw, output_dir=output, chunker="paragraph", chunk_size=80, chunk_overlap=0,
        dataset_version="original",
    ))
    pipeline.run()
    return DataPipeline(replace(pipeline.config, input_dir=None, dataset_version="fallback"))


@pytest.fixture
def legacy(tmp_path):
    output = tmp_path / "legacy"
    doc = {
        "doc_id": "legacy", "canonical_url": "https://example.test/legacy", "title": "Legacy",
        "sections": [{"text": "Reviewed text."}], "rights_status": "licensed",
        "review_correction_ids": ["review-one"], "fetched_at": "earlier",
        "raw_path": "raw/legacy.html", "sha256": "capture-digest",
    }
    write_jsonl(output / "documents.jsonl", [doc])
    write_jsonl(output / "chunks.jsonl", [
        {"chunk_id": "legacy-chunk", "doc_id": "legacy", "text": "Reviewed text.", "rights_status": "licensed"},
    ])
    write_jsonl(output / "provenance.jsonl", [
        {"doc_id": "legacy", "source_records": [{"path": "raw/legacy.html"}], "review_correction_ids": ["review-one"]},
    ])
    write_jsonl(output / "review/correction-ledger.jsonl", [{"correction_id": "review-one"}])
    write_json(output / "review/provenance-overlays.json", {"legacy": {"verified": True}})
    write_json(output / "review/term-scan.json", {"count": 1})
    return DataPipeline(DataConfig(output_dir=output))


def _rows(pipeline, table, id_key="doc_id"):
    return {row[id_key]: row for row in read_jsonl(pipeline.config.output_dir / f"{table}.jsonl")}


def _manifest(pipeline):
    return json.loads((pipeline.config.output_dir / "manifest.json").read_text(encoding="utf-8"))


def _snapshot(root):
    paths = [root, *root.rglob("*")]
    return {path.relative_to(root): (path.stat().st_mtime_ns, path.read_bytes() if path.is_file() else None)
            for path in paths}


def test_add_keeps_existing_rows_and_version(pipeline):
    output = pipeline.config.output_dir
    doc_file = output / "documents.jsonl"
    original = read_jsonl(doc_file)
    original_line = json.dumps(original[0], separators=(",", ":")) + "\r\n"
    doc_file.write_bytes((original_line + json.dumps(original[1]) + "\n").encode())
    doc_file.chmod(0o640)
    result = pipeline.update(documents=[{"canonical_url": "local://new", "text": "New content."}])
    new_id = hashlib.sha256(b"local://new").hexdigest()[:16]
    assert result["dataset_version"] == "original"
    assert result["summary"]["added_doc_ids"] == [new_id]
    assert result["summary"]["added_chunk_ids"] == [f"{new_id}-000-000"]
    assert doc_file.read_bytes().startswith(original_line.encode())
    assert S_IMODE(doc_file.stat().st_mode) == 0o640
    assert _rows(pipeline, "documents")[new_id]["rights_status"] == pipeline.config.rights_status
    assert _rows(pipeline, "provenance")[new_id]["chunk_config"] == {
        "chunker": "paragraph", "chunk_size": 80, "chunk_overlap": 0,
    }
    assert _manifest(pipeline)["file_hashes"] == verify_dataset(output)["file_hashes"]


def test_legacy_add_and_rechunk_preserve_review_files(legacy):
    output = legacy.config.output_dir
    review = _snapshot(output / "review")
    document, = _rows(legacy, "documents").values()
    provenance, = _rows(legacy, "provenance").values()
    result = legacy.update(documents=[{"text": "New content."}])
    assert result["dataset_version"] == legacy.config.dataset_version
    assert _rows(legacy, "documents")["legacy"] == document
    assert _rows(legacy, "provenance")["legacy"] == provenance
    assert "legacy-chunk" in _rows(legacy, "chunks", "chunk_id")

    result = legacy.update(collect=False, rechunk_doc_ids=["legacy"])
    assert result["summary"]["rechunked_doc_ids"] == ["legacy"]
    chunks = _rows(legacy, "chunks", "chunk_id")
    assert "legacy-chunk" not in chunks
    assert chunks["legacy-000-000"]["text"] == "Reviewed text."
    assert chunks["legacy-000-000"]["section_heading"] == ""
    assert "license_status" not in chunks["legacy-000-000"]
    assert _snapshot(output / "review") == review


def test_document_update_by_id_removes_old_chunks(pipeline):
    beta_chunks = [row for row in _rows(pipeline, "chunks", "chunk_id").values() if row["doc_id"] == "beta"]
    result = pipeline.update(documents=[RawDocument("alpha", "local://alpha", "Alpha", "Short replacement.")])
    assert result["summary"]["updated_doc_ids"] == ["alpha"]
    assert result["summary"]["removed_chunk_ids"] == ["alpha-000-001", "alpha-000-002"]
    chunks = list(_rows(pipeline, "chunks", "chunk_id").values())
    assert [row["text"] for row in chunks if row["doc_id"] == "alpha"] == ["Short replacement."]
    assert [row for row in chunks if row["doc_id"] == "beta"] == beta_chunks
    assert _rows(pipeline, "provenance")["alpha"]["previous_content_sha256s"] == [
        hashlib.sha256(b"A" * 215).hexdigest(),
    ]


@pytest.mark.parametrize("identity", [{"doc_id": "alpha"}, {"canonical_url": "local://alpha"}])
def test_metadata_only_update_preserves_content(pipeline, identity):
    before = _rows(pipeline, "documents")["alpha"]
    chunks = _rows(pipeline, "chunks", "chunk_id")
    result = pipeline.update(documents=[{**identity, "title": "New title"}])
    assert result["summary"]["updated_doc_ids"] == ["alpha"]
    after = _rows(pipeline, "documents")["alpha"]
    assert after == {**before, "title": "New title"}
    assert _rows(pipeline, "chunks", "chunk_id") == {
        chunk_id: {**row, "title": "New title"} if row["doc_id"] == "alpha" else row
        for chunk_id, row in chunks.items()
    }


@pytest.mark.parametrize("document", [
    {"doc_id": "alpha", "text": ""},
    {"canonical_url": "local://alpha", "sections": []},
    RawDocument("alpha", "local://alpha", "Alpha", "  \n"),
])
def test_update_rejects_empty_replacement(pipeline, document):
    before = _snapshot(pipeline.config.output_dir)
    with pytest.raises(ValueError, match="Cannot replace document alpha with empty content"):
        pipeline.update(documents=[document])
    assert _snapshot(pipeline.config.output_dir) == before


def test_update_allows_unavailable_capture(pipeline):
    result = pipeline.update(documents=[{"doc_id": "alpha", "text": "", "capture_completeness": "unavailable"}])
    assert result["summary"]["chunks_removed"] == 3
    assert _rows(pipeline, "documents")["alpha"]["capture_completeness"] == "unavailable"


def test_legacy_html_sections_are_unchanged_on_resubmission(legacy):
    output = legacy.config.output_dir
    document = _rows(legacy, "documents")["legacy"]
    document.update(source_type="html", sections=[{"heading": "Reviewed", "level": 2, "text": "Reviewed text."}])
    write_jsonl(output / "documents.jsonl", [document])
    before = _snapshot(output)
    assert legacy.update(documents=[document])["summary"]["documents_unchanged"] == 1
    assert _snapshot(output) == before

    legacy.update(documents=[{"canonical_url": document["canonical_url"], "title": "New title"}])
    assert _rows(legacy, "documents")["legacy"]["sections"] == document["sections"]
    assert _rows(legacy, "chunks", "chunk_id")["legacy-chunk"]["title"] == "New title"

    legacy.update(documents=[{**document, "title": "New title"}], force=True)
    chunk, = _rows(legacy, "chunks", "chunk_id").values()
    assert chunk["section_heading"] == "Reviewed"
    assert chunk["section_level"] == 2
    assert chunk["text"] == "Reviewed text."
    assert _rows(legacy, "documents")["legacy"]["sections"] == document["sections"]


def test_document_update_by_url_preserves_provenance_and_corrections(legacy):
    old = _rows(legacy, "documents")["legacy"]
    provenance = _rows(legacy, "provenance")["legacy"]
    result = legacy.update(documents=[{
        "doc_id": "other-id", "canonical_url": old["canonical_url"], "title": old["title"],
        "text": "Revised text.", "rights_status": old["rights_status"], "source_path": "revised.html",
    }])
    assert result["summary"]["updated_doc_ids"] == ["legacy"]
    document, = _rows(legacy, "documents").values()
    assert document["doc_id"] == "legacy"
    for key in ("review_correction_ids", "raw_path", "fetched_at", "sha256"):
        assert document[key] == old[key]
    updated, = _rows(legacy, "provenance").values()
    assert updated["source_records"] == provenance["source_records"]
    assert updated["review_correction_ids"] == ["review-one"]
    assert updated["source_path"] == "revised.html"
    assert updated["previous_content_sha256s"] == [hashlib.sha256(b"Reviewed text.").hexdigest()]
    assert updated["updated_at"]
    assert list(_rows(legacy, "chunks", "chunk_id")) == ["legacy-000-000"]


def test_document_correction_override_preserves_provenance_history(legacy):
    write_jsonl(legacy.config.output_dir / "review/correction-ledger.jsonl", [
        {"correction_id": "review-one"}, {"correction_id": "review-two"},
    ])
    legacy.update(documents=[{
        "doc_id": "legacy", "text": "New review.", "review_correction_ids": ["review-two"],
    }])
    assert _rows(legacy, "documents")["legacy"]["review_correction_ids"] == ["review-two"]
    assert _rows(legacy, "provenance")["legacy"]["review_correction_ids"] == ["review-one", "review-two"]


def test_document_noop_force_and_new_chunking(pipeline):
    output = pipeline.config.output_dir
    doc = RawDocument("alpha", "local://alpha", "", "A" * 215)
    before = _snapshot(output)
    result = pipeline.update(documents=[doc])
    assert result["changed"] is False
    assert result["summary"]["documents_unchanged"] == 1
    assert _snapshot(output) == before
    assert pipeline.update(documents=[doc], force=True)["summary"]["updated_doc_ids"] == ["alpha"]

    changed = DataPipeline(replace(pipeline.config, chunk_size=60))
    result = changed.update(documents=[doc])
    assert result["summary"]["updated_doc_ids"] == ["alpha"]
    assert result["summary"]["added_chunk_ids"] == ["alpha-000-003"]
    assert _rows(pipeline, "documents")["alpha"]["title"] == "Alpha"


def test_partial_rechunk_retains_global_config_until_all_documents_match(tmp_path):
    original_config = {"chunker": "paragraph", "chunk_size": 80, "chunk_overlap": 0}
    new_config = {**original_config, "chunk_size": 50}
    alpha = {"doc_id": "alpha", "text": "A" * 215}
    beta = {"doc_id": "beta", "text": "B" * 130}
    raw = tmp_path / "raw"
    write_jsonl(raw / "documents.jsonl", [alpha, beta])
    pipeline = DataPipeline(DataConfig(input_dir=raw, output_dir=tmp_path / "output", **original_config))
    pipeline.run()

    reconfigured = DataPipeline(replace(pipeline.config, input_dir=None, chunk_size=50))
    assert reconfigured.update(rechunk_doc_ids=["alpha"])["summary"]["rechunked_doc_ids"] == ["alpha"]
    assert _rows(pipeline, "provenance")["alpha"]["chunk_config"] == new_config
    assert {key: _manifest(pipeline)["config"][key] for key in original_config} == original_config
    assert reconfigured.update(documents=[alpha])["changed"] is False

    result = reconfigured.update(documents=[beta])
    assert result["summary"]["updated_doc_ids"] == ["beta"]
    assert result["summary"]["added_chunk_ids"] == ["beta-000-002"]
    assert _rows(pipeline, "provenance")["beta"]["chunk_config"] == new_config
    assert {key: _manifest(pipeline)["config"][key] for key in new_config} == new_config


def test_redacted_document_retains_correct_content_hash(pipeline):
    redacting = DataPipeline(replace(pipeline.config, redactor="regex_pii"))
    row = {"doc_id": "private", "text": "Contact person@example.test"}
    result = redacting.update(documents=[row])
    doc = _rows(pipeline, "documents")["private"]
    assert doc["text"] == "Contact [REDACTED_EMAIL]"
    assert doc["content_sha256"] == hashlib.sha256(doc["text"].encode()).hexdigest()
    assert result["redaction_counts"]["email"] == 2
    assert redacting.update(documents=[row])["changed"] is False


def test_remove_and_rechunk_without_collecting(pipeline):
    class UnexpectedCollector:
        def collect(self, config):
            pytest.fail("Should not collect when collect is False")

    reconfigured = DataPipeline(replace(pipeline.config, chunk_size=60), collector=UnexpectedCollector())
    result = reconfigured.update(
        documents=[{"doc_id": "third", "text": "Third."}], collect=False, rechunk_doc_ids=["alpha"],
    )
    assert result["summary"]["rechunked_doc_ids"] == ["alpha"]
    result = reconfigured.update(collect=False, remove_doc_ids=["alpha"], remove_urls=["local://beta"], rechunk_all=True)
    assert result["summary"]["removed_doc_ids"] == ["alpha", "beta"]
    assert result["summary"]["rechunked_doc_ids"] == ["third"]
    assert result["counts"] == {"documents": 1, "chunks": 1, "provenance": 1}
    assert set(_rows(pipeline, "provenance")) == {"third"}
    assert {row["doc_id"] for row in _rows(pipeline, "chunks", "chunk_id").values()} == {"third"}


def test_collection_resolution_for_injected_collector(pipeline):
    class FixtureCollector:
        def collect(self, config):
            return [RawDocument("collected", "local://collected", "", "Collected text.")]

    collecting = DataPipeline(pipeline.config, collector=FixtureCollector())
    result = collecting.update(documents=[{"doc_id": "sent", "text": "Sent text."}])
    assert result["summary"]["added_doc_ids"] == ["sent"]
    assert collecting.update()["summary"]["added_doc_ids"] == ["collected"]
    assert collecting.update(documents=[{"doc_id": "sent", "text": "New sent text."}], collect=True)["summary"][
        "documents_unchanged"
    ] == 1


@pytest.mark.parametrize(("request_args", "message"), [
    ({"documents": [{"doc_id": "alpha", "canonical_url": "local://beta", "text": "Conflict"}]}, "Conflicting"),
    ({"documents": [{"doc_id": "alpha", "text": "One"}, {"canonical_url": "local://alpha", "text": "Two"}]}, "Duplicate"),
    ({"documents": [{"doc_id": "alpha", "text": "One"}], "remove_doc_ids": ["alpha"]}, "Cannot remove and update"),
    ({"remove_doc_ids": ["missing"]}, "Unknown doc_id"),
    ({"remove_urls": ["local://missing"]}, "Unknown canonical_url"),
    ({"rechunk_doc_ids": ["missing"]}, "Unknown doc_id"),
    ({"rechunk_doc_ids": ["alpha"], "remove_doc_ids": ["alpha"]}, "Cannot remove and re-chunk"),
    ({}, "Specify documents"),
])
def test_invalid_document_edits(pipeline, request_args, message):
    before = _snapshot(pipeline.config.output_dir)
    with pytest.raises(ValueError, match=message):
        pipeline.update(**request_args)
    assert _snapshot(pipeline.config.output_dir) == before


def test_ambiguous_url(pipeline):
    path = pipeline.config.output_dir / "documents.jsonl"
    first, second = read_jsonl(path)
    second["canonical_url"] = first["canonical_url"]
    write_jsonl(path, [first, second])
    with pytest.raises(ValueError, match="Ambiguous canonical_url"):
        pipeline.update(documents=[{"canonical_url": first["canonical_url"], "text": "Ambiguous."}])


def test_chunk_add_explicit_and_auto_ids(pipeline):
    result = pipeline.update_chunks(add=[
        {"doc_id": "alpha", "text": "Automatic."},
        {"doc_id": "alpha", "text": "Explicit.", "chunk_id": "alpha-manual-001"},
    ])
    assert result["summary"]["added_chunk_ids"] == ["alpha-manual-002", "alpha-manual-001"]
    chunks = _rows(pipeline, "chunks", "chunk_id")
    auto = chunks["alpha-manual-002"]
    assert auto["rights_status"] == "unreviewed-local"
    assert auto["license_status"] == "unknown"
    assert auto["chunk_index"] == 3
    assert auto["section_heading"] == ""
    assert auto["section_level"] == 0
    assert auto["review_correction_ids"] == []
    assert result["dataset_version"] == "original"
    assert _manifest(pipeline)["config"]["chunker"] == "paragraph"


def test_chunk_update_reparent_upsert_remove_and_redact(legacy):
    output = legacy.config.output_dir
    legacy.update(documents=[{"doc_id": "new", "text": "New document."}])
    redacting = DataPipeline(replace(legacy.config, redactor="regex_pii"))
    result = redacting.update_chunks(
        update=[{"chunk_id": "legacy-chunk", "doc_id": "new", "text": "Write to person@example.test",
                 "section_heading": "person@example.test", "review_correction_ids": ["review-one"]}],
        upsert=[{"chunk_id": "manual", "doc_id": "legacy", "text": "Added by upsert."}],
        remove=["new-000-000"],
    )
    assert result["summary"]["updated_chunk_ids"] == ["legacy-chunk"]
    assert result["summary"]["added_chunk_ids"] == ["manual"]
    assert result["summary"]["removed_chunk_ids"] == ["new-000-000"]
    assert result["redaction_counts"] == {"email": 2}
    chunk = _rows(legacy, "chunks", "chunk_id")["legacy-chunk"]
    assert chunk["doc_id"] == "new"
    assert chunk["rights_status"] == "licensed"
    assert chunk["review_correction_ids"] == ["review-one"]
    assert chunk["text"] == "Write to [REDACTED_EMAIL]"
    assert chunk["section_heading"] == "[REDACTED_EMAIL]"
    result = redacting.update_chunks(upsert=[{"chunk_id": "manual", "text": "Updated by upsert."}])
    assert result["summary"]["updated_chunk_ids"] == ["manual"]
    assert result["redaction_counts"] == {"email": 2}
    result = redacting.update_chunks(update=[{"chunk_id": "manual", "text": "Updated by upsert."}])
    assert result["changed"] is False
    assert result["summary"]["chunks_unchanged"] == 1
    assert verify_dataset(output)["chunks"] == 2


@pytest.mark.parametrize(("field", "value"), [
    ("section_heading", ["me@example.org"]), ("section_level", True), ("section_level", "2"),
    ("title", ["me@example.org"]), ("canonical_url", {}), ("source_type", None),
])
def test_chunk_edits_reject_invalid_metadata_types(pipeline, field, value):
    redacting = DataPipeline(replace(pipeline.config, redactor="regex_pii"))
    before = _snapshot(pipeline.config.output_dir)
    with pytest.raises(ValueError, match=field):
        redacting.update_chunks(update=[{"chunk_id": "alpha-000-000", field: value}])
    assert _snapshot(pipeline.config.output_dir) == before


def test_chunk_edits_redact_titles_and_nested_extra_fields(pipeline):
    redacting = DataPipeline(replace(pipeline.config, redactor="regex_pii"))
    patch = {
        "chunk_id": "alpha-000-000", "title": "Contact me@example.org",
        "extra": {"contacts": ["me@example.org", {"secondary": "you@example.org"}]},
        "notes": ("us@example.org",),
    }
    assert redacting.update_chunks(update=[patch])["redaction_counts"] == {"email": 4}
    row = _rows(pipeline, "chunks", "chunk_id")[patch["chunk_id"]]
    assert row["title"] == "Contact [REDACTED_EMAIL]"
    assert row["extra"] == {"contacts": ["[REDACTED_EMAIL]", {"secondary": "[REDACTED_EMAIL]"}]}
    assert row["notes"] == ["[REDACTED_EMAIL]"]
    assert redacting.update_chunks(update=[patch])["changed"] is False


@pytest.mark.parametrize(("edits", "message"), [
    ({"add": [{"doc_id": "missing", "text": "New."}]}, "unknown doc_id"),
    ({"add": [{"doc_id": "alpha", "text": "New.", "chunk_id": "alpha-000-000"}]}, "Duplicate chunk_id"),
    ({"add": [{"doc_id": "alpha", "text": "New.", "chunk_id": " "}]}, "Missing chunk_id"),
    ({"add": [{"doc_id": "alpha", "text": " "}]}, "non-empty text"),
    ({"add": [{"doc_id": "alpha", "text": "New.", "rights_status": "", "license_status": ""}]}, "Missing rights"),
    ({"update": [{"chunk_id": "missing", "text": "New."}]}, "Unknown chunk_id"),
    ({"update": [{"chunk_id": "alpha-000-000", "doc_id": "missing"}]}, "unknown doc_id"),
    ({"update": [{"chunk_id": "alpha-000-000", "text": None}]}, "non-empty text"),
    ({"update": [{"chunk_id": "alpha-000-000", "review_correction_ids": ["missing"]}]}, "Unknown review_correction_ids"),
    ({"update": [{"chunk_id": "alpha-000-000", "text": "New."}], "remove": ["alpha-000-000"]}, "Conflicting"),
    ({"remove": ["missing"]}, "Unknown chunk_id"),
    ({}, "Specify chunk edits"),
])
def test_invalid_chunk_edits(pipeline, edits, message):
    before = _snapshot(pipeline.config.output_dir)
    with pytest.raises(ValueError, match=message):
        pipeline.update_chunks(**edits)
    assert _snapshot(pipeline.config.output_dir) == before


@pytest.mark.parametrize("failure", ["stage-validation", "replace", "after-replace", "output-validation"])
def test_rollback_preserves_files_and_mtimes(pipeline, failure, monkeypatch):
    output = pipeline.config.output_dir
    before = _snapshot(output)
    real_replace = Path.replace
    real_verify = updates.verify_dataset

    def replace_path(path, target):
        if failure == "replace" and target == output / "chunks.jsonl":
            raise OSError("simulated replace failure")
        replaced = real_replace(path, target)
        if failure == "after-replace" and target == output / "chunks.jsonl":
            raise KeyboardInterrupt("simulated interruption after replacement")
        return replaced

    def verify(path):
        if (failure == "stage-validation" and path.parent == output) or (
            failure == "output-validation" and path == output
        ):
            raise ValueError("simulated validation failure")
        return real_verify(path)

    monkeypatch.setattr(Path, "replace", replace_path)
    monkeypatch.setattr(updates, "verify_dataset", verify)
    with pytest.raises((ValueError, OSError, KeyboardInterrupt), match="simulated"):
        pipeline.update(documents=[{"doc_id": "extra", "text": "Added text."}])
    assert _snapshot(output) == before


def test_rollback_keeps_backup_and_restores_other_files(pipeline, monkeypatch):
    output = pipeline.config.output_dir
    before = _snapshot(output)
    real_replace = os.replace
    real_verify = updates.verify_dataset
    restored = []

    def replace_path(source, target):
        if Path(source).parent.name.startswith(".nextlab-backup-"):
            restored.append(target.name)
            if target.name == "chunks.jsonl":
                raise OSError("simulated rollback failure")
        return real_replace(source, target)

    def verify(path):
        if path == output:
            raise ValueError("simulated live verification failure")
        return real_verify(path)

    monkeypatch.setattr(os, "replace", replace_path)
    monkeypatch.setattr(updates, "verify_dataset", verify)
    with pytest.raises(ValueError, match="simulated live verification failure") as failure:
        pipeline.update(documents=[{"doc_id": "extra", "text": "Added text."}])
    assert restored == ["manifest.json", "provenance.jsonl", "chunks.jsonl", "documents.jsonl"]
    recovery, = output.glob(".nextlab-backup-*")
    assert str(recovery) in failure.value.__notes__[0]
    assert (recovery / "chunks.jsonl").read_bytes() == before[Path("chunks.jsonl")][1]
    for name in ("manifest.json", "provenance.jsonl", "documents.jsonl"):
        assert (output / name).read_bytes() == before[Path(name)][1]


@pytest.mark.parametrize("existing_ledger", [False, True])
def test_run_failed_staging_verification_preserves_existing_files(pipeline, existing_ledger, monkeypatch):
    from nextlab.data import pipeline as pipeline_module

    output = pipeline.config.output_dir
    ledger = output / "review/correction-ledger.jsonl"
    if existing_ledger:
        write_jsonl(ledger, [{"correction_id": "keep"}])
    else:
        ledger.unlink()
        ledger.parent.rmdir()
    before = _snapshot(output)
    ledger_bytes = ledger.read_bytes() if existing_ledger else b""

    class Collector:
        def collect(self, config):
            return [RawDocument("replacement", "local://replacement", "Replacement", "New content.")]

    def fail_verification(path):
        assert path.parent == output
        assert (path / "manifest.json").is_file()
        assert (path / "review/correction-ledger.jsonl").read_bytes() == ledger_bytes
        raise ValueError("simulated staging verification failure")

    monkeypatch.setattr(pipeline_module, "verify_dataset", fail_verification)
    with pytest.raises(ValueError, match="simulated staging verification failure"):
        DataPipeline(pipeline.config, collector=Collector()).run()
    assert _snapshot(output) == before


def test_run_rolls_back_new_files_when_live_verification_fails(tmp_path, monkeypatch):
    from nextlab.data import pipeline as pipeline_module

    raw = tmp_path / "raw"
    write_jsonl(raw / "documents.jsonl", [{"text": "New content."}])
    output = tmp_path / "output"

    def verify(path):
        if path == output:
            raise ValueError("simulated live verification failure")
        return verify_dataset(path)

    monkeypatch.setattr(pipeline_module, "verify_dataset", verify)
    with pytest.raises(ValueError, match="simulated live verification failure"):
        DataPipeline(DataConfig(input_dir=raw, output_dir=output)).run()
    assert list(output.iterdir()) == []


@pytest.fixture
def clean_data_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith("NEXTLAB_DATA_"):
            monkeypatch.delenv(name)


@pytest.mark.usefixtures("clean_data_env")
def test_update_cli_dry_run_and_version_sources(pipeline, tmp_path, monkeypatch, capsys):
    output = pipeline.config.output_dir
    before = _snapshot(output)
    real_hashes = verify_dataset(output)["file_hashes"]
    args = ["update", "--dataset-dir", str(output), "--rechunk-all", "--chunker", "paragraph",
            "--chunk-size", "80", "--chunk-overlap", "0"]
    assert main([*args, "--output-dir", str(tmp_path / "unused"), "--dry-run", "--json"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["changed"] and preview["dry_run"]
    assert preview["dataset_version"] == "original"
    assert preview["file_hashes"] == real_hashes
    assert _snapshot(output) == before
    assert main(args) == 0
    assert capsys.readouterr().out.startswith("Updated dataset original")
    assert _manifest(pipeline)["dataset_version"] == "original"

    config = tmp_path / "data.toml"
    config.write_text('dataset_version = "configured"\n', encoding="utf-8")
    version_only = ["update", "--dataset-dir", str(output), "--config", str(config), "--json"]
    assert main(version_only) == 0
    assert json.loads(capsys.readouterr().out)["dataset_version"] == "configured"
    assert _manifest(pipeline)["config"]["chunker"] == "paragraph"
    monkeypatch.setenv("NEXTLAB_DATA_DATASET_VERSION", "environment")
    assert main(version_only) == 0
    assert json.loads(capsys.readouterr().out)["dataset_version"] == "environment"
    assert main([*version_only, "--dataset-version", "explicit"]) == 0
    assert json.loads(capsys.readouterr().out)["dataset_version"] == "explicit"


@pytest.mark.usefixtures("clean_data_env")
def test_chunk_cli_file_inline_remove_and_apply(pipeline, tmp_path, capsys):
    output = pipeline.config.output_dir

    def cli(command, *arguments):
        assert main(["chunks", command, "--dataset-dir", str(output), *arguments]) == 0
        return capsys.readouterr().out

    add_path = tmp_path / "add.json"
    write_json(add_path, [{"chunk_id": "from-file", "doc_id": "beta", "text": "From JSON."}])
    result = json.loads(cli("add", "--file", str(add_path), "--doc-id", "beta", "--text", "Inline.", "--json"))
    assert result["summary"]["added_chunk_ids"] == ["from-file", "beta-manual-001"]
    assert cli("update", "--chunk-id", "from-file", "--text", "Updated.").startswith("Updated dataset original")
    assert json.loads(cli("upsert", "--doc-id", "beta", "--chunk-id", "upserted", "--text", "Upserted.", "--json"))[
        "summary"
    ]["added_chunk_ids"] == ["upserted"]
    remove_file = tmp_path / "remove.json"
    write_json(remove_file, [{"chunk_id": "from-file"}])
    assert json.loads(cli("remove", "--file", str(remove_file), "--chunk-id", "upserted", "--json"))["summary"][
        "removed_chunk_ids"
    ] == ["from-file", "upserted"]

    patch = tmp_path / "changes.jsonl"
    write_jsonl(patch, [
        {"op": "remove", "chunk_id": "beta-manual-001"},
        {"op": "update", "chunk_id": "alpha-000-000", "text": "Shorter."},
        {"op": "add", "doc_id": "beta", "text": "An extra chunk."},
    ])
    before = _snapshot(output)
    preview = json.loads(cli("apply", "--patch", str(patch), "--dry-run", "--json"))
    assert preview["dry_run"] and preview["summary"]["chunks_updated"] == 1
    assert _snapshot(output) == before
    result = json.loads(cli("apply", "--patch", str(patch), "--dataset-version", "next", "--json"))
    assert result["dataset_version"] == "next"
    assert _manifest(pipeline)["dataset_version"] == "next"
    assert _rows(pipeline, "chunks", "chunk_id")["alpha-000-000"]["text"] == "Shorter."

    object_patch = tmp_path / "changes.json"
    write_json(object_patch, {"remove": ["beta-000-000"], "upsert": [{"doc_id": "missing", "text": "Unknown."}]})
    assert main(["chunks", "apply", "--dataset-dir", str(output), "--patch", str(object_patch)]) == 2
    assert "unknown doc_id" in capsys.readouterr().err
    assert "beta-000-000" in _rows(pipeline, "chunks", "chunk_id")


@pytest.mark.parametrize("collector_kind", ["base", "inherited", "legacy_override"])
def test_web_update_dry_run_does_not_create_files(pipeline, monkeypatch, collector_kind):
    from nextlab.data import adapters
    from nextlab_scraper import collector

    before = _snapshot(pipeline.config.output_dir)

    class Response(BytesIO):
        def __init__(self, url):
            self.url = url
            if url.endswith("/robots.txt"):
                super().__init__(b"User-agent: *\nDisallow:")
                self.headers = {"Content-Type": "text/plain"}
            else:
                super().__init__(b"<h1>Web</h1><p>Collected text.</p>")
                self.headers = {"Content-Type": "text/html"}

        def geturl(self):
            return self.url

    def unexpected(*args, **kwargs):
        pytest.fail("A dry run attempted a disk write")

    class InheritedCrawler(adapters.WebCrawlerCollector):
        pass

    class LegacyCrawler(adapters.WebCrawlerCollector):
        def collect(self, config):
            return super().collect(config)

    monkeypatch.setattr(collector.urllib.request, "urlopen", lambda request, **kwargs: Response(request.full_url))
    monkeypatch.setattr(collector.Fetcher, "_pace", lambda self: None)
    monkeypatch.setattr(collector.Fetcher, "_write_body", unexpected)
    monkeypatch.setattr(adapters, "TemporaryDirectory", unexpected)
    monkeypatch.setattr(updates, "TemporaryDirectory", unexpected)
    monkeypatch.setattr(Path, "mkdir", unexpected)
    custom = {"base": None, "inherited": InheritedCrawler(), "legacy_override": LegacyCrawler()}
    config = replace(pipeline.config, collector="web_crawler", seed_urls=["https://example.test/page"])
    crawler = DataPipeline(config, collector=custom[collector_kind])
    if collector_kind == "legacy_override":
        with pytest.raises(ValueError, match="must accept dry_run"):
            crawler.update(dry_run=True)
    else:
        result = crawler.update(dry_run=True)
        assert result["summary"]["documents_added"] == 1
    assert _snapshot(pipeline.config.output_dir) == before


def test_metadata_only_update_preserves_manual_chunks_and_redactions(tmp_path):
    raw = tmp_path / "raw"
    raw_text = "Reach team@example.org for Alpha details."
    write_jsonl(raw / "docs.jsonl", [
        {"doc_id": "alpha", "title": "Original Title", "text": raw_text},
    ])
    output = tmp_path / "dataset"
    pipeline = DataPipeline(DataConfig(input_dir=raw, output_dir=output, redactor="regex_pii", chunk_size=120, chunk_overlap=0))
    initial = pipeline.run()
    assert initial["redaction_counts"]["email"] == 2

    pipeline.update_chunks(
        update=[{
            "chunk_id": "alpha-000-000",
            "title": "Curated title for lead@example.org",
            "text": "Manually curated Alpha text for staff@example.org.",
        }],
        add=[{
            "chunk_id": "alpha-manual-001",
            "doc_id": "alpha",
            "title": "Manual note for ops@example.org",
            "text": "Extra manual note.",
        }],
    )
    assert _manifest(pipeline)["redaction_counts"]["email"] == 5

    # Replacing a manually redacted title with clean text drops stale manual_redactions.title
    # while preserving manual text redactions and manual chunks.
    result = pipeline.update(documents=[{"doc_id": "alpha", "title": "Updated Title"}])
    assert result["summary"]["documents_updated"] == 1
    chunks = _rows(pipeline, "chunks", "chunk_id")
    assert set(chunks) == {"alpha-000-000", "alpha-manual-001"}
    assert chunks["alpha-000-000"]["title"] == "Updated Title"
    assert chunks["alpha-000-000"]["text"] == "Manually curated Alpha text for [REDACTED_EMAIL]."
    assert chunks["alpha-000-000"]["manual_redactions"] == {"text": {"email": 1}}
    assert chunks["alpha-manual-001"]["title"] == "Updated Title"
    assert chunks["alpha-manual-001"]["text"] == "Extra manual note."
    assert "manual_redactions" not in chunks["alpha-manual-001"]
    assert result["redaction_counts"]["email"] == 3

    # Repeated partial metadata edits with PII do not accumulate, and clean edits drop the title count.
    for title in ("Contact bob@example.org", "Contact carol@example.org"):
        result = pipeline.update(documents=[{"doc_id": "alpha", "title": title}])
        assert result["redaction_counts"]["email"] == 4
    result = pipeline.update(documents=[{"doc_id": "alpha", "title": "Clean Title"}])
    assert result["redaction_counts"]["email"] == 3

    # Resubmitting identical raw text with successive title changes does not accumulate redactions.
    for title in ("Title 1", "Title 2", "Title 3"):
        result = pipeline.update(documents=[{"doc_id": "alpha", "title": title, "text": raw_text}])
        assert result["redaction_counts"]["email"] == 3
        assert set(_rows(pipeline, "chunks", "chunk_id")) == {"alpha-000-000", "alpha-manual-001"}


def test_metadata_only_update_does_not_resurrect_deleted_chunks(pipeline):
    alpha_chunks = [cid for cid, row in _rows(pipeline, "chunks", "chunk_id").items() if row["doc_id"] == "alpha"]
    assert alpha_chunks
    pipeline.update_chunks(remove=alpha_chunks)
    assert not [row for row in _rows(pipeline, "chunks", "chunk_id").values() if row["doc_id"] == "alpha"]

    result = pipeline.update(documents=[{"doc_id": "alpha", "title": "Renamed Without Chunks"}])
    assert result["summary"]["documents_updated"] == 1
    assert _rows(pipeline, "documents")["alpha"]["title"] == "Renamed Without Chunks"
    assert not [row for row in _rows(pipeline, "chunks", "chunk_id").values() if row["doc_id"] == "alpha"]

    rechunked = pipeline.update(rechunk_doc_ids=["alpha"])
    assert rechunked["summary"]["rechunked_doc_ids"] == ["alpha"]
    assert [row for row in _rows(pipeline, "chunks", "chunk_id").values() if row["doc_id"] == "alpha"]


@pytest.mark.parametrize("bad_patch, message", [
    ({"chunk_index": {"contact": "me@example.org"}}, "chunk_index must be an integer"),
    ({"chunk_index": True}, "chunk_index must be an integer"),
    ({"rights_status": ["me@example.org"]}, "rights_status must be a string"),
    ({"rights_status": None}, "rights_status must be a string"),
    ({"license_status": {"email": "me@example.org"}}, "license_status must be a string"),
    ({"license_status": None}, "license_status must be a string"),
    ({"manual_redactions": {"text": {"email": 99}}}, "manual_redactions is managed"),
])
def test_chunk_update_rejects_malformed_exempt_fields(pipeline, bad_patch, message):
    redacting = DataPipeline(replace(pipeline.config, redactor="regex_pii"))
    with pytest.raises(ValueError, match=message):
        redacting.update_chunks(add=[{"doc_id": "beta", "text": "Clean chunk.", **bad_patch}])
    if "rights_status" in bad_patch or "license_status" in bad_patch:
        raw = RawDocument("gamma", "local://gamma", "Gamma", "Clean body.", **bad_patch)
        with pytest.raises(ValueError, match=message):
            redacting.update(documents=[raw])


def test_manifest_history_is_capped(pipeline):
    output = pipeline.config.output_dir
    manifest = _manifest(pipeline)
    history = [{"timestamp": str(number)} for number in range(50)]
    manifest["update_history"] = history
    write_json(output / "manifest.json", manifest)
    result = pipeline.update_chunks(dataset_version="second")
    assert result["dataset_version"] == "second"
    manifest = _manifest(pipeline)
    assert manifest["update_history"][:-1] == history[1:]
    assert manifest["last_update"] == manifest["update_history"][-1]
    assert manifest["last_update"]["operation"] == "chunks"
