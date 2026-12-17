"""Configuration and adapter interfaces for retrieval and generation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from nextlab.config import ConfigError
from nextlab_rag.answering import PROMPT_STYLES as PROMPT_STYLES
from nextlab_rag.chat import DEFAULT_RERANK_MODEL, ChatBackend as ChatBackend
from nextlab_rag.indexing import EMBEDDING_MODEL, RETRIEVAL_MODES as RETRIEVAL_MODES

RERANKER_NAMES = ("none", "cross_encoder", "fastembed")
BACKEND_NAMES = ("auto", "openai", "hf")
EMBEDDER_NAMES = ("fastembed", "hashing")


class Embedder(Protocol):
    def token_count(self, text: str) -> int: ...

    def embed(self, texts: Iterable[str], batch_size: int = 32, parallel: int | None = None) -> Iterable[Any]: ...

    def query_embed(self, query: str) -> Iterable[Any]: ...


class Retriever(Protocol):
    """Return ranked hits in the format returned by search_corpus."""

    def search(
        self, question: str, *, limit: int, candidate_limit: int, retrieval_mode: str, text_query: str | None,
    ) -> list[dict[str, Any]]: ...


class Reranker(Protocol):
    def rerank(self, question: str, texts: Sequence[str], *, batch_size: int = 16) -> Iterable[float]: ...


class PromptBuilder(Protocol):
    def __call__(self, question: str, sources: list[dict[str, Any]]) -> list[dict[str, str]]: ...


@dataclass
class RagConfig:
    repo_root: Path = Path(".")
    dataset_dir: Path | None = None
    rag_dir: Path | None = None
    embedder: str = "fastembed"
    embedding_model: str = EMBEDDING_MODEL
    embedding_dim: int = 384
    retrieval_mode: str = "hybrid"
    reranker: str = "none"
    rerank_model: str = DEFAULT_RERANK_MODEL
    rerank_device: str = "auto"
    top_k: int = 5
    candidate_limit: int = 50
    rerank_limit: int = 50
    max_per_doc: int = 0
    prompt_style: str = "qwen"
    backend: str = "auto"
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None
    model_path: Path | None = None
    load_in_4bit: bool = False
    enable_thinking: bool = False
    timeout: float = 60.0

    def __post_init__(self) -> None:
        for field, choices in (
            ("embedder", EMBEDDER_NAMES),
            ("retrieval_mode", RETRIEVAL_MODES),
            ("reranker", RERANKER_NAMES),
            ("prompt_style", PROMPT_STYLES),
            ("backend", BACKEND_NAMES),
        ):
            if getattr(self, field) not in choices:
                raise ConfigError(f"{field} must be one of {', '.join(choices)}")
        for field in ("repo_root", "dataset_dir", "rag_dir", "model_path"):
            value = getattr(self, field)
            if value is None and field != "repo_root":
                continue
            if not isinstance(value, (str, Path)):
                raise ConfigError(f"{field} must be a path")
            setattr(self, field, Path(value).expanduser())
        for field in ("embedding_dim", "top_k", "candidate_limit", "rerank_limit", "max_per_doc"):
            if type(getattr(self, field)) is not int:
                raise ConfigError(f"{field} must be an integer")
        if not 1 <= self.top_k <= 50:
            raise ConfigError("top_k must be between 1 and 50")
        if self.candidate_limit < self.top_k:
            raise ConfigError("candidate_limit must be at least top_k")
        if self.embedding_dim < 1 or self.rerank_limit < 1 or self.max_per_doc < 0:
            raise ConfigError("embedding_dim and rerank_limit must be positive and max_per_doc must be non-negative")
        if type(self.timeout) not in (int, float) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ConfigError("timeout must be positive and finite")
        for field in ("embedding_model", "rerank_model", "rerank_device", "base_url", "model", "api_key"):
            value = getattr(self, field)
            if value is None and field in {"base_url", "model", "api_key"}:
                continue
            if not isinstance(value, str) or (field != "api_key" and not value.strip()):
                raise ConfigError(f"{field} must be a string" + ("" if field == "api_key" else " with a value"))
        for field in ("load_in_4bit", "enable_thinking"):
            if type(getattr(self, field)) is not bool:
                raise ConfigError(f"{field} must be a boolean")
