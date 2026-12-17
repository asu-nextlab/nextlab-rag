import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from nextlab.config import ConfigError, read_jsonl, write_jsonl
from nextlab.data import DataConfig, DataPipeline, RawDocument, run_reviewed_export, verify_dataset
from nextlab.data.cli import main


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "guide.md").write_bytes(b"# Guide\r\nFirst  paragraph.\r\n\r\nSecond paragraph.\r\n## Details\r\nMore text.\r\n")
    (raw / "plain.txt").write_text("A plain text file.", encoding="utf-8")
    (raw / "page.html").write_text(
        "<script>hide this</script><style>hide this too</style><h1>Page</h1><p>Page &amp; text.</p>", encoding="utf-8",
    )
    write_jsonl(raw / "records.jsonl", [
        {"doc_id": "provided", "canonical_url": "https://example.test/record", "text": "Recorded text.",
         "rights_status": "licensed", "license_status": "CC-BY-4.0", "capture_completeness": "partial",
         "completeness_note": "A page is missing."},
        {"text": "A second record."},
    ])
    (raw / "record.json").write_text('{"text": "A JSON object."}', encoding="utf-8")
    for name in (".hidden.txt", ".private/hidden.txt", "__pycache__/ignored.txt", "ignored.bin"):
        path = raw / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("Excluded text.", encoding="utf-8")
    return raw


def test_local_dataset_loads_in_rag(raw_dir: Path) -> None:
    from nextlab_rag.indexing import _load_corpus

    output = raw_dir / "dataset-out"
    pipeline = DataPipeline(DataConfig(input_dir=raw_dir, output_dir=output, dataset_version="v2"))
    manifest = pipeline.run()
    assert manifest["dataset_version"] == "v2"
    assert manifest["counts"] == {"documents": 6, "chunks": 7, "provenance": 6}
    assert (output / "review" / "correction-ledger.jsonl").read_bytes() == b""
    corpus = _load_corpus(output)
    assert manifest["file_hashes"] == verify_dataset(output)["file_hashes"] == corpus.file_hashes
    guide_id = hashlib.sha256(b"guide.md").hexdigest()[:16]
    assert list(corpus.documents)[0] == guide_id
    assert corpus.documents[guide_id]["sections"] == [
        {"heading": "Guide", "level": 1, "text": "First paragraph.\n\nSecond paragraph."},
        {"heading": "Details", "level": 2, "text": "More text."},
    ]
    assert corpus.chunks[0]["chunk_id"] == f"{guide_id}-000-000"
    assert corpus.chunks[2]["text"] == "Page & text."
    assert corpus.chunks[2]["section_heading"] == "Page"
    assert corpus.documents["provided"]["completeness_note"] == "A page is missing."
    assert corpus.documents["provided"]["capture_completeness"] == "partial"
    assert corpus.provenance["provided"]["source_path"] == "records.jsonl"
    assert corpus.chunks_by_id["provided-000-000"]["license_status"] == "CC-BY-4.0"
    assert any(doc["canonical_url"] == "local://records.jsonl#2" for doc in corpus.documents.values())
    assert pipeline.run() == manifest


def test_normalizers_and_chunkers_are_swappable(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    text = "# Heading\r\nFirst  paragraph.\r\n\r\nSecond paragraph.\r\n\r\n" + "x" * 60
    (raw / "guide.md").write_bytes(text.encode())
    config = DataConfig(input_dir=raw, output_dir=tmp_path / "window", chunk_size=50, chunk_overlap=0)
    DataPipeline(config).run()
    paragraph_dir = tmp_path / "paragraph"
    DataPipeline(replace(config, output_dir=paragraph_dir, chunker="paragraph")).run()
    window = read_jsonl(config.output_dir / "chunks.jsonl")
    paragraphs = read_jsonl(paragraph_dir / "chunks.jsonl")
    assert window[0]["text"] == "First paragraph. Second paragraph."
    assert [row["text"] for row in paragraphs] == ["First paragraph.\n\nSecond paragraph.", "x" * 50, "x" * 10]
    assert set(window[0]) == set(paragraphs[0])

    verbatim_dir = tmp_path / "verbatim"
    DataPipeline(replace(config, output_dir=verbatim_dir, normalizer="passthrough", chunker="paragraph")).run()
    doc, = read_jsonl(verbatim_dir / "documents.jsonl")
    assert doc["text"] == text
    assert doc["sections"] == [{"heading": "", "level": 0, "text": text}]
    assert doc["content_sha256"] == hashlib.sha256(text.encode()).hexdigest()


def test_injected_collector_and_redactor_counts(tmp_path: Path) -> None:
    samples = ["person@example.test", "+1 (602) 555-0100", "sk-1234567890123456", "hf_a1b2c3d4e5f6g7h8",
               "ghp_a1b2c3d4e5f6g7h8", "AKIA1234567890123456"]
    text = " ".join(samples)

    class FixtureCollector:
        def collect(self, config: DataConfig) -> list[RawDocument]:
            return [RawDocument("doc", "local://doc", "Fixture", text)]

    config = DataConfig(output_dir=tmp_path / "plain", collector="injected")
    manifest = DataPipeline(config, collector=FixtureCollector()).run()
    assert manifest["redaction_counts"] == {}
    assert read_jsonl(config.output_dir / "chunks.jsonl")[0]["text"] == text

    output = tmp_path / "redacted"
    manifest = DataPipeline(replace(config, output_dir=output, redactor="regex_pii"), collector=FixtureCollector()).run()
    assert manifest["redaction_counts"] == {"email": 2, "phone": 2, "secret": 8}
    prov, = read_jsonl(output / "provenance.jsonl")
    assert prov["redactions"] == manifest["redaction_counts"]
    for name in ("documents.jsonl", "chunks.jsonl", "provenance.jsonl"):
        stored = (output / name).read_text(encoding="utf-8")
        assert all(sample not in stored for sample in samples)
    assert read_jsonl(output / "chunks.jsonl")[0]["text"].split() == [
        "[REDACTED_EMAIL]", "[REDACTED_PHONE]", *(["[REDACTED_SECRET]"] * 4),
    ]


@pytest.mark.parametrize(("problem", "message"), [
    ("missing", "Missing required dataset file"),
    ("provenance", "provenance doc_id sets do not match"),
    ("duplicate", "Duplicate chunk_id"),
    ("empty", "must have non-empty text"),
    ("orphan", "references an unknown doc_id"),
    ("rights", "Missing rights or license status"),
])
def test_verify_rejects_invalid_datasets(raw_dir: Path, tmp_path: Path, problem: str, message: str) -> None:
    output = tmp_path / "output"
    DataPipeline(DataConfig(input_dir=raw_dir, output_dir=output)).run()
    chunk_path = output / "chunks.jsonl"
    chunks = read_jsonl(chunk_path)
    if problem == "missing":
        (output / "review" / "correction-ledger.jsonl").unlink()
    elif problem == "provenance":
        write_jsonl(output / "provenance.jsonl", [])
    else:
        if problem == "duplicate":
            chunks.append(chunks[0])
        elif problem == "empty":
            chunks[0]["text"] = " \n"
        elif problem == "orphan":
            chunks[0]["doc_id"] = "missing"
        elif problem == "rights":
            del chunks[0]["rights_status"], chunks[0]["license_status"]
        write_jsonl(chunk_path, chunks)
    with pytest.raises(ValueError, match=message):
        verify_dataset(output)


def test_run_preserves_ledger_and_rejects_duplicate_docs(raw_dir: Path, tmp_path: Path) -> None:
    output = tmp_path / "output"
    ledger = output / "review" / "correction-ledger.jsonl"
    entries = [{"correction_id": "retained"}]
    write_jsonl(ledger, entries)
    pipeline = DataPipeline(DataConfig(input_dir=raw_dir, output_dir=output))
    manifest = pipeline.run()
    assert read_jsonl(ledger) == entries
    write_jsonl(raw_dir / "duplicate.jsonl", [{"doc_id": "provided", "text": "Duplicate document."}])
    with pytest.raises(ValueError, match="Duplicate doc_id"):
        pipeline.run()
    assert verify_dataset(output)["file_hashes"] == manifest["file_hashes"]


def test_run_and_verify_cli(raw_dir: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    config = tmp_path / "data.toml"
    config.write_text('chunk_size = 120\nchunk_overlap = 0\ndataset_version = "file"\n', encoding="utf-8")
    monkeypatch.setenv("NEXTLAB_DATA_CHUNK_SIZE", "90")
    monkeypatch.setenv("NEXTLAB_DATA_DATASET_VERSION", "env")
    output = tmp_path / "cli"
    assert main([
        "run", "--config", str(config), "--input-dir", str(raw_dir), "--output-dir", str(output),
        "--dataset-version", "cli", "--json",
    ]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["dataset_version"] == "cli"
    assert manifest["config"]["chunk_size"] == 90
    assert manifest["config"]["chunk_overlap"] == 0
    assert main(["verify", "--dataset-dir", str(output), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True
    with pytest.raises(ConfigError, match="Unknown chunker"):
        DataPipeline(DataConfig(chunker="unregistered"))


def test_web_crawler_uses_configured_seeds_and_page_limit(tmp_path: Path, monkeypatch) -> None:
    from nextlab_scraper.collector import FetchResult, Fetcher

    calls = []

    def fetch(self, url, source_type, kind, **kwargs):
        calls.append(url)
        if kind == "robots":
            return FetchResult(url, url, 200, "text/plain", b"User-agent: *\nDisallow:")
        return FetchResult(url, url, 200, "text/html", b'<h2>Crawled</h2><p>Visible <a href="/next">page</a></p>')

    monkeypatch.setattr(Fetcher, "fetch", fetch)
    output = tmp_path / "output"
    start = "https://example.test/start"
    config = DataConfig(output_dir=output, collector="web_crawler", seed_urls=[start], max_pages=1)
    manifest = DataPipeline(config).run()
    assert manifest["counts"]["documents"] == 1
    assert calls == ["https://example.test/robots.txt", start]
    doc, = read_jsonl(output / "documents.jsonl")
    assert doc["sections"] == [{"heading": "Crawled", "level": 2, "text": "Visible page"}]
    assert doc["rights_status"] == "unreviewed-public"
    with pytest.raises(ValueError, match="requires at least one seed"):
        DataPipeline(replace(config, seed_urls=[])).run()


def test_reviewed_export_uses_isolated_directories(raw_dir: Path, tmp_path: Path, capsys) -> None:
    capture = tmp_path / "capture"
    DataPipeline(DataConfig(input_dir=raw_dir, output_dir=capture / "normalized")).run()
    review = tmp_path / "review-input"
    write_jsonl(review / "correction-ledger.jsonl", [])
    args = ["export", "--repo-root", str(tmp_path), "--export-dir", "scratch", "--review-dir", review.name, "--json"]
    assert main([*args, "--input-dir", capture.name]) == 0
    assert json.loads(capsys.readouterr().out)["verification"]["documents"] == 6
    assert main([*args, "--verify-only"]) == 0
    assert json.loads(capsys.readouterr().out)["chunks"] == 7
    with pytest.raises(ValueError, match="outside the live dataset"):
        run_reviewed_export(tmp_path, Path("dataset/overwrite"), review)
    assert not (tmp_path / "dataset").exists()
