"""Configuration and component interfaces for the data pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from nextlab.config import ConfigError


@dataclass
class RawDocument:
    doc_id: str
    canonical_url: str
    title: str
    text: str
    source_type: str = "text"
    source_path: str | None = None
    sections: list[dict[str, Any]] = field(default_factory=list)
    rights_status: str = "unreviewed-local"
    license_status: str = "unknown"
    capture_completeness: str | None = None
    completeness_note: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DataConfig:
    input_dir: Path | None = None
    output_dir: Path = Path("dataset-out")
    collector: str = "local_files"
    normalizer: str = "default"
    redactor: str = "none"
    chunker: str = "sliding_window"
    chunk_size: int = 1200
    chunk_overlap: int = 150
    rights_status: str = "unreviewed-local"
    license_status: str = "unknown"
    seed_urls: list[str] = field(default_factory=list)
    max_pages: int = 20
    dataset_version: str = "v1"

    def __post_init__(self) -> None:
        if type(self.chunk_size) is not int or self.chunk_size < 50:
            raise ConfigError("chunk_size must be an integer of at least 50")
        if type(self.chunk_overlap) is not int or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ConfigError("chunk_overlap must be an integer from 0 up to chunk_size minus 1")
        if type(self.max_pages) is not int or self.max_pages < 1:
            raise ConfigError("max_pages must be a positive integer")
        if not isinstance(self.seed_urls, list) or any(not isinstance(url, str) for url in self.seed_urls):
            raise ConfigError("seed_urls must be a list of URLs")


class SourceCollector(Protocol):
    def collect(self, config: DataConfig) -> list[RawDocument]: ...


class DocumentNormalizer(Protocol):
    def normalize(self, doc: RawDocument, config: DataConfig) -> dict[str, Any]: ...


class Redactor(Protocol):
    def redact(self, document: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]: ...


class Chunker(Protocol):
    def chunk(self, document: dict[str, Any], config: DataConfig) -> list[dict[str, Any]]: ...
