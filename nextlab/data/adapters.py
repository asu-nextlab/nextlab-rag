"""Built-in collectors, normalizers, redactors, and chunkers."""

import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit

from nextlab.config import read_jsonl

from .interfaces import DataConfig, RawDocument

_SOURCE_TYPES = {".txt": "text", ".md": "markdown", ".html": "html", ".htm": "html", ".pdf": "pdf"}
_MARKDOWN_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_REDACTIONS = (
    ("email", re.compile(r"[\w.%+-]+@[\w.-]+\.[a-zA-Z]{2,}\b")),
    ("phone", re.compile(r"(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\w)")),
    ("secret", re.compile(r"(?<![\w-])(?:(?:sk-|hf_|ghp_)[\w-]{12,}|AKIA[A-Z0-9]{16})(?![\w-])", re.ASCII)),
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _raw_record(row: dict[str, Any], defaults: RawDocument) -> RawDocument:
    values = {
        name: row.get(name) if row.get(name) is not None else fallback
        for name, fallback in asdict(defaults).items()
    }
    return RawDocument(**values)


def _read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list) and all(isinstance(row, dict) for row in data):
        return data
    raise ValueError(f"Expected a JSON object or a list of objects in {path}")


class LocalFilesCollector:
    def collect(self, config: DataConfig) -> list[RawDocument]:
        if config.input_dir is None or not Path(config.input_dir).is_dir():
            raise ValueError("local_files requires an existing input_dir")
        root = Path(config.input_dir).resolve()
        output = Path(config.output_dir).resolve()
        if root == output:
            raise ValueError("input_dir and output_dir must be different directories")

        paths = []
        for directory, dirs, files in os.walk(root):
            parent = Path(directory)
            dirs[:] = [
                name for name in dirs
                if not name.startswith(".") and name != "__pycache__" and parent / name != output
            ]
            paths.extend(parent / name for name in files if not name.startswith("."))

        documents = []
        for path in sorted(paths, key=lambda path: path.relative_to(root).as_posix()):
            suffix = path.suffix.lower()
            if suffix not in _SOURCE_TYPES and suffix not in {".json", ".jsonl"}:
                continue
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            rows = self._read(path, suffix)
            for index, row in enumerate(rows, start=1):
                identity = relative if len(rows) == 1 else f"{relative}#{index}"
                documents.append(_raw_record(row, RawDocument(
                    doc_id=_sha256(identity)[:16],
                    canonical_url=f"local://{identity}",
                    title=path.stem,
                    text="",
                    source_type=_SOURCE_TYPES.get(suffix, suffix[1:]),
                    source_path=relative,
                    rights_status=config.rights_status,
                    license_status=config.license_status,
                )))
        return documents

    @staticmethod
    def _read(path: Path, suffix: str) -> list[dict[str, Any]]:
        if suffix in {".json", ".jsonl"}:
            return _read_records(path)
        if suffix == ".pdf":
            from nextlab_scraper.collector import extract_pdf_text_with_status

            text, status = extract_pdf_text_with_status(path)
            completeness = "partial" if status.endswith("_truncated") else None
            return [{
                "text": text or "",
                "capture_completeness": completeness if text else "unavailable",
                "completeness_note": status,
            }]
        with path.open(encoding="utf-8", newline="") as source:
            return [{"text": source.read()}]


class _UnsavedCrawlPath(PurePosixPath):
    def mkdir(self, *, parents: bool, exist_ok: bool) -> None:
        pass


class WebCrawlerCollector:
    def collect(self, config: DataConfig, *, dry_run: bool = False) -> list[RawDocument]:
        from nextlab_scraper.collector import Collector, CollectorConfig, Fetcher, canonicalize_url, has_sensitive_query

        class UnsavedFetcher(Fetcher):
            def _write_body(self, body: bytes, url: str, mime: str, kind: str) -> tuple[str, str]:
                return "", hashlib.sha256(body).hexdigest()

        if not config.seed_urls:
            raise ValueError("web_crawler requires at least one seed URL")
        seeds_by_origin: dict[str, list[str]] = {}
        for index, url in enumerate(config.seed_urls, start=1):
            seed = canonicalize_url(url)
            supplied = urlsplit(url)
            if not seed or supplied.username is not None or has_sensitive_query(seed):
                raise ValueError(f"Invalid or credential-bearing seed URL at position {index}")
            parsed = urlsplit(seed)
            origin = f"{parsed.scheme}://{parsed.netloc}/"
            seeds_by_origin.setdefault(origin, []).append(seed)

        documents: dict[str, RawDocument] = {}
        remaining = config.max_pages
        # The scraper creates a run directory on construction and saves HTTP bodies.
        workspace = nullcontext(_UnsavedCrawlPath(".")) if dry_run else TemporaryDirectory(prefix="nextlab-crawl-")
        with workspace as temporary:
            root = temporary if isinstance(temporary, _UnsavedCrawlPath) else Path(temporary)
            for index, (origin, seeds) in enumerate(seeds_by_origin.items()):
                if remaining <= 0:
                    break
                crawler = Collector(CollectorConfig(
                    base_url=origin,
                    output_dir=root / str(index),
                    max_html_pages=remaining,
                    chunk_chars=config.chunk_size,
                    chunk_overlap=config.chunk_overlap,
                ))
                if dry_run:
                    crawler.fetcher = UnsavedFetcher(crawler.config, crawler.run_dir)
                # Use the page crawl so the adapter only starts from the configured seeds.
                for seed in seeds:
                    crawler._queue_url(seed, origin, crawler.page_queue, crawler.page_seen, "seed_page")
                crawler._fetch_robots()
                crawler._process_pages()
                remaining -= crawler.html_count
                for url, row in sorted(crawler.documents.items()):
                    documents.setdefault(url, _raw_record(row, RawDocument(
                        doc_id=_sha256(url)[:16],
                        canonical_url=url,
                        title="",
                        text="",
                        source_type="web",
                        rights_status="unreviewed-public",
                        license_status=config.license_status,
                    )))
        return list(documents.values())


def _normalize_text(text: str) -> str:
    lines = (" ".join(line.split()) for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _section(text: str, heading: str = "", level: int = 0) -> dict[str, Any]:
    return {"heading": heading, "level": level, "text": text}


def _markdown_sections(text: str) -> list[dict[str, Any]]:
    sections = []
    heading, level = "", 0
    lines = []
    for line in text.splitlines():
        match = _MARKDOWN_HEADING.fullmatch(line)
        if match is None:
            lines.append(line)
            continue
        if lines or heading:
            sections.append(_section(_normalize_text("\n".join(lines)), heading, level))
        heading, level = _normalize_text(match[2]), len(match[1])
        lines = []
    sections.append(_section(_normalize_text("\n".join(lines)), heading, level))
    return [section for section in sections if section["text"] or section["heading"]]


def _normalized_document(doc: RawDocument, text: str, sections: list[dict[str, Any]]) -> dict[str, Any]:
    return {**asdict(doc), "text": text, "sections": sections, "content_sha256": _sha256(text)}


class DefaultNormalizer:
    def normalize(self, doc: RawDocument, config: DataConfig) -> dict[str, Any]:
        source_type = doc.source_type.lower()
        if doc.sections:
            sections = [
                _section(_normalize_text(section["text"]), _normalize_text(section.get("heading", "")), section.get("level", 0))
                for section in doc.sections
            ]
            text = _normalize_text(doc.text) or "\n\n".join(section["text"] for section in sections).strip()
        elif source_type in {"html", "htm", "text/html"}:
            from nextlab_scraper.collector import parse_html_document

            parsed = parse_html_document(doc.text)
            text, sections = parsed["text"], parsed["sections"]
        else:
            sections = _markdown_sections(doc.text) if source_type in {"markdown", "md", "text/markdown"} else []
            text = "\n\n".join(section["text"] for section in sections if section["text"]) if sections else _normalize_text(doc.text)
        return _normalized_document(doc, text, sections or [_section(text)])


class PassthroughNormalizer:
    def normalize(self, doc: RawDocument, config: DataConfig) -> dict[str, Any]:
        return _normalized_document(doc, doc.text, [_section(doc.text)])


class NoOpRedactor:
    def redact(self, document: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
        return deepcopy(document), {}


class RegexPiiRedactor:
    def redact(self, document: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
        result = deepcopy(document)
        counts: Counter[str] = Counter()

        def redact_string(value: str) -> str:
            for name, pattern in _REDACTIONS:
                value, count = pattern.subn(f"[REDACTED_{name.upper()}]", value)
                if count:
                    counts[name] += count
            return value

        def redact_fields(row: dict[str, Any], *fields: str) -> None:
            for field in fields:
                value = row.get(field)
                if isinstance(value, str):
                    row[field] = redact_string(value)

        def redact_nested(value: Any) -> Any:
            if isinstance(value, str):
                return redact_string(value)
            if isinstance(value, dict):
                return {k: redact_nested(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [redact_nested(item) for item in value]
            return value

        redact_fields(result, "text", "title")
        if isinstance(result.get("text"), str) and "content_sha256" in result:
            result["content_sha256"] = _sha256(result["text"])
        for section in result.get("sections", []):
            redact_fields(section, "text", "heading")
        if "metadata" in result:
            result["metadata"] = redact_nested(result["metadata"])
        return result, dict(counts)


def _make_chunks(
    document: dict[str, Any], split: Callable[[str], Iterable[str]],
) -> list[dict[str, Any]]:
    doc_id = document.get("doc_id", "")
    fields = ("doc_id", "canonical_url", "title", "source_type", "rights_status", "license_status")
    metadata = {key: document[key] for key in fields if key in document}
    sections = document.get("sections") or [_section(document.get("text", ""))]
    chunks = []
    for section_index, section in enumerate(sections):
        for chunk_index, text in enumerate(split(section.get("text", ""))):
            chunks.append({
                **metadata,
                "chunk_id": f"{doc_id}-{section_index:03d}-{chunk_index:03d}",
                "section_heading": section.get("heading", ""),
                "section_level": section.get("level", 0),
                "chunk_index": chunk_index,
                "text": text,
                "review_correction_ids": [],
            })
    return chunks


class SlidingWindowChunker:
    def chunk(self, document: dict[str, Any], config: DataConfig) -> list[dict[str, Any]]:
        from nextlab_scraper.collector import chunk_text

        return _make_chunks(document, lambda text: chunk_text(text, max_chars=config.chunk_size, overlap=config.chunk_overlap))


def _paragraph_chunks(text: str, limit: int) -> Iterator[str]:
    pending = ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for value in re.split(r"\n[ \t]*\n", text):
        paragraph = value.strip()
        if not paragraph:
            continue
        if pending and len(pending) + 2 + len(paragraph) <= limit:
            pending += "\n\n" + paragraph
            continue
        if pending:
            yield pending
        last_start = (len(paragraph) - 1) // limit * limit
        for start in range(0, last_start, limit):
            chunk = paragraph[start:start + limit].strip()
            if chunk:
                yield chunk
        pending = paragraph[last_start:].strip()
    if pending:
        yield pending


class ParagraphChunker:
    def chunk(self, document: dict[str, Any], config: DataConfig) -> list[dict[str, Any]]:
        return _make_chunks(document, lambda text: _paragraph_chunks(text, config.chunk_size))
