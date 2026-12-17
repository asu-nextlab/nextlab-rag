"""Build the built-in embedding, retrieval, reranking, and chat adapters."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

from nextlab_rag import indexing
from nextlab_rag.chat import (
    DEFAULT_CHAT_MODEL_NAME, LocalCrossEncoderReranker, LocalHFChatBackend, OpenAIChatBackend, resolve_model_path,
)
from nextlab_rag.errors import RagConfigError

from .interfaces import ChatBackend, Embedder, RagConfig, Reranker

if TYPE_CHECKING:
    import numpy as np

_TOKENS = re.compile(r"[^\W_]+")


class HashingEmbedder:
    """Embed normalized words and character trigrams without model files."""

    def __init__(self, dim: int = 384) -> None:
        if type(dim) is not int or dim < 1:
            raise ValueError("embedding dimension must be a positive integer")
        self.model_name = f"hashing:v1:{dim}"
        self.embedding_size = dim
        self._spec = f"blake2b-trigram-v1-d{dim}"
        self.artifact_identity = {
            "source": "hashing-embedder",
            "revision": f"v1-d{dim}",
            "files": {"algorithm": self._spec},
        }

    def model_metadata(self) -> tuple[str, str]:
        return "hashing-v1", hashlib.sha256(self._spec.encode()).hexdigest()

    def token_count(self, text: str) -> int:
        return len(_TOKENS.findall(text))

    def _vector(self, text: str) -> np.ndarray:
        import numpy as np

        vector = np.zeros(self.embedding_size, dtype=np.float32)
        for token in _TOKENS.findall(text.casefold()):
            bounded = f"^{token}$"
            features = [f"word:{token}"]
            features.extend(f"tri:{bounded[start:start + 3]}" for start in range(len(bounded) - 2))
            for feature in features:
                digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
                value = int.from_bytes(digest, "little")
                bucket = (value >> 1) % self.embedding_size
                vector[bucket] += 1.0 if value & 1 else -1.0
        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
        return vector

    def embed(self, texts: Iterable[str], batch_size: int = 32, parallel: int | None = None) -> Iterator[np.ndarray]:
        for text in texts:
            yield self._vector(text)

    def query_embed(self, query: str) -> Iterator[np.ndarray]:
        yield self._vector(query)


class FastIndexRetriever:
    def __init__(
        self, repo_root: Path, dataset_dir: Path, rag_dir: Path, model_name: str, get_embedder: Callable[[], Embedder],
    ) -> None:
        self.repo_root = repo_root
        self.dataset_dir = dataset_dir
        self.rag_dir = rag_dir
        self.model_name = model_name
        self.get_embedder = get_embedder

    def search(
        self,
        question: str,
        *,
        limit: int,
        candidate_limit: int,
        retrieval_mode: str,
        text_query: str | None,
        reranker: Any | None = None,
        rerank_limit: int = 50,
        max_per_doc: int = 0,
    ) -> list[dict[str, Any]]:
        embedder = self.get_embedder()
        return indexing.search_corpus(
            question, self.repo_root, dataset_dir=self.dataset_dir, rag_dir=self.rag_dir,
            model_name=getattr(embedder, "model_name", None) or self.model_name, embedder=embedder,
            limit=limit, candidate_limit=candidate_limit,
            retrieval_mode=retrieval_mode, text_query=text_query, rerank=reranker is not None,
            reranker=reranker, rerank_limit=rerank_limit, max_per_doc=max_per_doc,
        )


class NoOpReranker:
    def rerank(self, question: str, texts: Sequence[str], *, batch_size: int = 16) -> list[float]:
        return [0.0] * len(texts)


class FastEmbedReranker:
    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._model = None
        self._lock = Lock()

    def warmup(self) -> None:
        with self._lock:
            if self._model is None:
                self._model = indexing._make_reranker(self._model_name, self._cache_dir)

    def rerank(self, question: str, texts: Sequence[str], *, batch_size: int = 16) -> Iterable[float]:
        self.warmup()
        return self._model.rerank(question, texts, batch_size=batch_size)


def _openai_backend(config: RagConfig) -> OpenAIChatBackend:
    if not config.base_url:
        raise RagConfigError("the OpenAI backend needs NEXTLAB_RAG_BASE_URL or --base-url")
    return OpenAIChatBackend(
        config.base_url, config.model or DEFAULT_CHAT_MODEL_NAME, api_key=config.api_key,
        timeout=config.timeout, enable_thinking=config.enable_thinking,
    )


def _hf_backend(config: RagConfig) -> LocalHFChatBackend:
    return LocalHFChatBackend(
        resolve_model_path(config.model_path, repo_root=config.repo_root),
        load_in_4bit=config.load_in_4bit, enable_thinking=config.enable_thinking,
    )


EMBEDDERS = {
    "fastembed": lambda config, cache_dir: indexing._load_embedder(config.embedding_model, cache_dir),
    "hashing": lambda config, cache_dir: HashingEmbedder(config.embedding_dim),
}
RERANKERS = {
    "none": lambda config, cache_dir: NoOpReranker(),
    "cross_encoder": lambda config, cache_dir: LocalCrossEncoderReranker(
        config.rerank_model, device=config.rerank_device,
    ),
    "fastembed": lambda config, cache_dir: FastEmbedReranker(config.rerank_model, cache_dir),
}
BACKENDS = {"openai": _openai_backend, "hf": _hf_backend}


def build_embedder(config: RagConfig, cache_dir: Path) -> Embedder:
    return EMBEDDERS[config.embedder](config, cache_dir)


def build_reranker(config: RagConfig, cache_dir: Path) -> Reranker:
    return RERANKERS[config.reranker](config, cache_dir)


def build_rag_backend(config: RagConfig) -> ChatBackend:
    backend = config.backend
    if backend == "auto":
        backend = "openai" if config.base_url else "hf"
    return BACKENDS[backend](config)
