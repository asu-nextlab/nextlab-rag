"""Use a configured dataset, index, and adapters for RAG and chat."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from threading import Lock
from typing import Any

from nextlab.config import redact_secrets
from nextlab_rag import indexing
from nextlab_rag.answering import ask
from nextlab_rag.chat import NextLabAssistant

from .adapters import FastIndexRetriever, build_embedder, build_rag_backend, build_reranker
from .interfaces import PROMPT_STYLES, ChatBackend, Embedder, RagConfig, Reranker, Retriever

RerankerAdapter = Reranker | Callable[[str, list[str]], Iterable[float]]


class RagPipeline:
    def __init__(
        self,
        config: RagConfig,
        *,
        embedder: Embedder | None = None,
        retriever: Retriever | None = None,
        reranker: RerankerAdapter | None = None,
        backend: ChatBackend | None = None,
    ) -> None:
        self.config = config
        self.repo_root = config.repo_root.resolve()
        self.dataset_dir = config.dataset_dir.resolve() if config.dataset_dir is not None else self.repo_root / "dataset"
        self.rag_dir = config.rag_dir.resolve() if config.rag_dir is not None else self.repo_root / ".rag"
        self._embedder = embedder
        self._retriever = retriever
        self._reranker = reranker
        self._backend = backend
        self._lock = Lock()
        self._rerank_by_default = reranker is not None or config.reranker != "none"
        self._index_retriever = FastIndexRetriever(
            self.repo_root, self.dataset_dir, self.rag_dir, self.effective_embedding_model, self._embedder_instance,
        )

    @property
    def effective_embedding_model(self) -> str:
        model = getattr(self._embedder, "model_name", None)
        if model:
            return model
        if self.config.embedder == "hashing":
            return f"hashing:v1:{self.config.embedding_dim}"
        return self.config.embedding_model

    def _embedder_instance(self) -> Embedder:
        with self._lock:
            if self._embedder is None:
                self._embedder = build_embedder(self.config, self.rag_dir / "cache")
            return self._embedder

    def _reranker_instance(self) -> RerankerAdapter:
        with self._lock:
            if self._reranker is None:
                config = self.config
                if config.reranker == "none":
                    config = replace(config, reranker="cross_encoder")
                self._reranker = build_reranker(config, self.rag_dir / "cache")
            return self._reranker

    def _backend_instance(self) -> ChatBackend:
        with self._lock:
            if self._backend is None:
                self._backend = build_rag_backend(self.config)
            return self._backend

    def build_index(self, batch_size: int = 32) -> dict[str, Any]:
        embedder = self._embedder_instance()
        return indexing.index_corpus(
            self.repo_root, dataset_dir=self.dataset_dir, rag_dir=self.rag_dir,
            model_name=self.effective_embedding_model, embedder=embedder, batch_size=batch_size,
        )

    def update_index(self, batch_size: int = 32, *, force_rebuild: bool = False) -> dict[str, Any]:
        embedder = self._embedder_instance()
        return indexing.update_index(
            self.repo_root, dataset_dir=self.dataset_dir, rag_dir=self.rag_dir,
            model_name=self.effective_embedding_model, embedder=embedder,
            batch_size=batch_size, force_rebuild=force_rebuild,
        )

    def warmup(self, warmup_reranker: bool = False) -> None:
        if self._retriever is None:
            embedder = self._embedder_instance()
            indexing.warm_search_index(
                self.repo_root, dataset_dir=self.dataset_dir, rag_dir=self.rag_dir,
                model_name=self.effective_embedding_model, embedder=embedder, retrieval_mode=self.config.retrieval_mode,
            )
        if warmup_reranker and self._rerank_by_default:
            warm_reranker = getattr(self._reranker_instance(), "warmup", None)
            if callable(warm_reranker):
                warm_reranker()

    def search(
        self,
        question: str,
        *,
        top_k: int | None = None,
        retrieval_mode: str | None = None,
        rerank: bool | None = None,
        candidate_limit: int | None = None,
        rerank_limit: int | None = None,
        max_per_doc: int | None = None,
        text_query: str | None = None,
    ) -> list[dict[str, Any]]:
        config = self.config
        limit = config.top_k if top_k is None else top_k
        mode = config.retrieval_mode if retrieval_mode is None else retrieval_mode
        candidates = config.candidate_limit if candidate_limit is None else candidate_limit
        rerank_limit = config.rerank_limit if rerank_limit is None else rerank_limit
        max_per_doc = config.max_per_doc if max_per_doc is None else max_per_doc
        if not question.strip():
            raise ValueError("question must not be empty")
        if type(limit) is not int or not 1 <= limit <= 50:
            raise ValueError("top_k must be between 1 and 50")
        if type(candidates) is not int or candidates < limit:
            raise ValueError("candidate_limit must be at least top_k")
        if type(rerank_limit) is not int or rerank_limit < 1:
            raise ValueError("rerank_limit must be positive")
        if type(max_per_doc) is not int or max_per_doc < 0:
            raise ValueError("max_per_doc must be non-negative")
        indexing._validate_retrieval_mode(mode)
        should_rerank = self._rerank_by_default if rerank is None else rerank
        if self._retriever is None:
            return self._index_retriever.search(
                question, limit=limit, candidate_limit=candidates, retrieval_mode=mode, text_query=text_query,
                reranker=self._reranker_instance() if should_rerank else None,
                rerank_limit=rerank_limit, max_per_doc=max_per_doc,
            )
        hits = self._retriever.search(
            question, limit=candidates, candidate_limit=candidates, retrieval_mode=mode, text_query=text_query,
        )[:candidates]
        if should_rerank and hits:
            hits = indexing._rerank_candidates(question, hits[:rerank_limit], self._reranker_instance())
        return indexing._select_hits(hits, limit, max_per_doc)

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        retrieval_mode: str | None = None,
        rerank: bool | None = None,
        prompt_style: str | None = None,
        clean: bool | None = None,
    ) -> dict[str, Any]:
        style = self.config.prompt_style if prompt_style is None else prompt_style
        if style not in PROMPT_STYLES:
            raise ValueError(f"prompt_style must be one of {', '.join(PROMPT_STYLES)}")
        hits = self.search(question, top_k=top_k, retrieval_mode=retrieval_mode, rerank=rerank)
        return ask(
            question, self.repo_root, retrieved_hits=hits, prompt_style=style, clean=clean,
            backend=self._backend_instance() if hits else None,
        )

    def _assistant_search(self, question: str) -> list[dict[str, Any]]:
        candidates = self.config.candidate_limit
        return self._retriever.search(
            question, limit=candidates, candidate_limit=candidates,
            retrieval_mode=self.config.retrieval_mode, text_query=None,
        )[:candidates]

    def create_assistant(
        self,
        *,
        mode: str = "auto",
        rag_style: str = "natural",
        top_k: int | None = None,
        rerank: bool | None = None,
        max_history_turns: int = 6,
    ) -> NextLabAssistant:
        config = self.config
        should_rerank = self._rerank_by_default if rerank is None else rerank
        return NextLabAssistant(
            self.repo_root, self._backend_instance(), dataset_dir=self.dataset_dir, rag_dir=self.rag_dir,
            embedding_model=self.effective_embedding_model, retrieval_mode=config.retrieval_mode, mode=mode,
            rag_style=rag_style, top_k=config.top_k if top_k is None else top_k, rerank=should_rerank,
            candidate_limit=config.candidate_limit, rerank_limit=config.rerank_limit, rerank_model=config.rerank_model,
            rerank_device=config.rerank_device, max_history_turns=max_history_turns,
            embedder=self._embedder, embedder_factory=self._embedder_instance,
            reranker=self._reranker_instance() if should_rerank or self._rerank_by_default else self._reranker,
            reranker_factory=self._reranker_instance,
            search_fn=self._assistant_search if self._retriever is not None else None,
        )

    def describe(self) -> dict[str, Any]:
        config = self.config
        backend = config.backend
        if backend == "auto":
            backend = "openai" if config.base_url else "hf"
        return {
            "config": redact_secrets(config),
            "dataset_dir": str(self.dataset_dir),
            "rag_dir": str(self.rag_dir),
            "embedder": config.embedder,
            "embedding_model": self.effective_embedding_model,
            "retrieval_mode": config.retrieval_mode,
            "reranker": config.reranker,
            "backend": getattr(self._backend, "name", backend),
        }
