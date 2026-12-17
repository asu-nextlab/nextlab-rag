from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nextlab.config import ConfigError, write_jsonl
from nextlab.rag import RagConfig, RagPipeline
from nextlab.rag.adapters import HashingEmbedder, build_reranker
from nextlab.rag.cli import main
from nextlab_rag import answering, indexing
from nextlab_rag.chat import CONVERSATIONAL_RAG_SYSTEM, NextLabAssistant, decide_route
from nextlab_rag.errors import IndexNotReadyError, RagConfigError, RagError

_QUESTION = "When did Indigo River open?"
_ANSWER = "Indigo River opened in Tempe in 2022. [S1]"


def _make_dataset(destination: Path) -> Path:
    rows = [
        {"doc_id": "indigo", "text": "Indigo River opened in Tempe in 2022."},
        {"doc_id": "astronomy", "text": "The telescope guide describes star maps."},
        {"doc_id": "museum", "text": "The museum archive holds Indigo River maps."},
    ]
    write_jsonl(destination / "documents.jsonl", rows)
    write_jsonl(destination / "chunks.jsonl", [{**row, "chunk_id": row["doc_id"]} for row in rows])
    write_jsonl(destination / "provenance.jsonl", [{"doc_id": row["doc_id"]} for row in rows])
    write_jsonl(destination / "review/correction-ledger.jsonl", [])
    return destination


@pytest.fixture
def pipeline(tmp_path: Path) -> RagPipeline:
    dataset = _make_dataset(tmp_path / "export")
    pipeline = RagPipeline(RagConfig(repo_root=tmp_path, dataset_dir=dataset, embedder="hashing", embedding_dim=96))
    manifest = pipeline.build_index()
    assert manifest["embedding_model"] == "hashing:v1:96"
    assert manifest["passage_count"] == 3
    return pipeline


def test_hashing_build_and_search_all_modes(pipeline: RagPipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline.warmup()
    for mode in ("hybrid", "dense"):
        hits = pipeline.search("Indigo River opened in Tempe in 2022.", retrieval_mode=mode)
        assert hits[0]["chunk_id"] == "indigo"
        assert hits[0]["score"] > 0

    def reject_query(*args):
        pytest.fail("BM25 called query_embed")

    monkeypatch.setattr(HashingEmbedder, "query_embed", reject_query)
    hits = pipeline.search("telescope guide", retrieval_mode="bm25")
    assert [hit["chunk_id"] for hit in hits] == ["astronomy"]
    assert indexing.search_corpus(
        "telescope guide", pipeline.repo_root, dataset_dir=pipeline.dataset_dir,
        model_name=pipeline.effective_embedding_model, retrieval_mode="bm25",
    ) == hits


def test_single_mode_keeps_the_best_passage_per_chunk() -> None:
    index = indexing._FastHybridIndex(
        np.array([[0.92, 0.39], [1.0, 0.0], [0.6, 0.8]]),
        [
            {"chunk_id": "a", "passage_text": "indigo maps in the museum"},
            {"chunk_id": "a", "passage_text": "indigo indigo"},
            {"chunk_id": "b", "passage_text": "indigo telescope"},
        ],
    )
    for mode, vector in (("dense", [1.0, 0.0]), ("bm25", None)):
        hits = index.search(vector, "indigo", 2, mode=mode)
        assert [hit["chunk_id"] for hit in hits] == ["a", "b"]
        assert hits[0]["passage_text"] == "indigo indigo"
        assert hits[0]["score"] > hits[1]["score"] > 0
    with pytest.raises(ValueError, match="retrieval_mode"):
        index.search(None, "indigo", 2, mode="unknown")


def test_rerank_pool_is_independent_and_empty_candidates_skip_reranking(pipeline: RagPipeline) -> None:
    calls = []

    def reranker(question, texts):
        calls.append(texts)
        return [0.0, 1.0]

    reranked = RagPipeline(pipeline.config, reranker=reranker)
    assert reranked.search("gibberish", retrieval_mode="bm25") == []
    assert not calls
    baseline = pipeline.search("Indigo River", candidate_limit=3, top_k=2)
    hits = reranked.search("Indigo River", candidate_limit=3, rerank_limit=2, top_k=1)
    assert calls == [[hit["passage_text"] for hit in baseline]]
    assert hits[0]["chunk_id"] == baseline[1]["chunk_id"]
    assert hits[0]["rerank_score"] == 1.0
    with pytest.raises(RagError, match="different number of scores than candidates"):
        reranked.search("Indigo River", candidate_limit=3, rerank_limit=1, top_k=1)


def test_dataset_path_is_part_of_the_validation_cache(
    pipeline: RagPipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = tmp_path / "other-export"
    for name in indexing._REQUIRED_FILES:
        target = other / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.hardlink_to(pipeline.dataset_dir / name)
    assert indexing._corpus_files_signature(pipeline.dataset_dir) == indexing._corpus_files_signature(other)
    other_pipeline = RagPipeline(RagConfig(
        repo_root=tmp_path, dataset_dir=other, rag_dir=pipeline.rag_dir, embedder="hashing", embedding_dim=96,
    ))
    original_load = indexing._load_corpus
    loaded = []

    def load(path):
        loaded.append(path)
        return original_load(path)

    monkeypatch.setattr(indexing, "_load_corpus", load)
    for active in (pipeline, other_pipeline, pipeline, other_pipeline):
        assert active.search("telescope", retrieval_mode="bm25")[0]["chunk_id"] == "astronomy"
    assert loaded == [pipeline.dataset_dir, other]

    write_jsonl(other / "chunks.jsonl", [{"chunk_id": "indigo", "doc_id": "indigo", "text": "Edited text."}])
    with pytest.raises(IndexNotReadyError, match="stale"):
        other_pipeline.search("telescope", retrieval_mode="bm25")
    assert pipeline.search("telescope", retrieval_mode="bm25")


class StubBackend:
    name = "stub"

    def __init__(self) -> None:
        self.calls = []

    def generate(self, messages, *, temperature, top_p, max_tokens):
        self.calls.append((messages, temperature, top_p, max_tokens))
        return _ANSWER

    def stream(self, messages, *, temperature, top_p, max_tokens):
        yield self.generate(messages, temperature=temperature, top_p=top_p, max_tokens=max_tokens)


class StubRetriever:
    def __init__(self) -> None:
        self.calls = []

    def search(self, question, *, limit, candidate_limit, retrieval_mode, text_query):
        self.calls.append((question, limit, candidate_limit, retrieval_mode, text_query))
        return [{
            "doc_id": "indigo", "chunk_id": "indigo", "passage_text": "Indigo River opened in Tempe in 2022.",
            "document": {"title": "Indigo River"}, "score": 4.0,
        }]


class StubReranker:
    def rerank(self, question, texts, *, batch_size=16):
        return [0.8] * len(texts)


@pytest.mark.parametrize("style", ["qwen", "compact", "json", "natural"])
def test_answer_swaps_prompt_retriever_reranker_and_backend(tmp_path: Path, style: str) -> None:
    retriever, reranker, backend = StubRetriever(), StubReranker(), StubBackend()
    pipeline = RagPipeline(RagConfig(repo_root=tmp_path), retriever=retriever, reranker=reranker, backend=backend)
    result = pipeline.answer(_QUESTION, prompt_style=style, retrieval_mode="bm25")
    assert result["answer"] == _ANSWER
    assert result["model"] == "stub"
    assert result["prompt_style"] == style
    assert result["citation_validation"]["valid"]
    assert result["sources"][0]["rerank_score"] == 0.8
    assert retriever.calls == [(_QUESTION, 50, 50, "bm25", None)]
    messages, *sampling = backend.calls[0]
    if style == "natural":
        assert messages[0]["content"] == CONVERSATIONAL_RAG_SYSTEM
        assert sampling == [0.15, 0.9, 384]
    else:
        assert sampling == [0.0, 1.0, 160]


def test_assistants_share_adapters_and_keep_separate_histories(pipeline: RagPipeline) -> None:
    embedder = pipeline._embedder
    reranker, backend = StubReranker(), StubBackend()
    pipeline = RagPipeline(pipeline.config, embedder=embedder, reranker=reranker, backend=backend)
    first = pipeline.create_assistant(mode="rag", top_k=20, rerank=False)
    second = pipeline.create_assistant(mode="rag")
    first.warmup()
    assert first.dataset_dir == pipeline.dataset_dir
    assert first._embedder is second._embedder is embedder
    assert first._reranker is second._reranker is reranker
    assert first.backend is second.backend is backend
    assert first.ask_turn(_QUESTION).text == _ANSWER
    assert first.history and not second.history
    assert second.ask_turn(_QUESTION).sources[0]["rerank_score"] == 0.8


def test_natural_ask_abstains_when_the_answer_has_no_citations(tmp_path: Path) -> None:
    backend = SimpleNamespace(name="stub", generate=lambda messages, **options: "Indigo River opened in 2022.")
    pipeline = RagPipeline(RagConfig(repo_root=tmp_path), retriever=StubRetriever(), backend=backend)
    result = pipeline.answer(_QUESTION, prompt_style="natural")
    assert result["abstained"]
    assert result["refusal_check"] == "citation_check"
    assert not result["citation_validation"]["valid"]


def test_injected_retriever_handles_assistant_routing(tmp_path: Path) -> None:
    retriever = StubRetriever()
    pipeline = RagPipeline(
        RagConfig(repo_root=tmp_path, retrieval_mode="bm25"), retriever=retriever, backend=StubBackend(),
    )
    assistant = pipeline.create_assistant()
    answer = assistant.ask_turn(_QUESTION)
    assert answer.route == "rag" and answer.reason == "retrieval_gate"
    assert retriever.calls[0][3] == "bm25"


@pytest.mark.parametrize("mode, high, low", [("dense", 0.55, 0.45), ("bm25", 3.0, 1.5)])
def test_mode_specific_gate(mode: str, high: float, low: float) -> None:
    question = "Quarterly astronomy telescope schedule"

    def route(score, passage_text):
        hit = {"score": score, "passage_text": passage_text}
        return decide_route(question, [], retrieval_mode=mode, retriever=lambda _: [hit]).route

    assert route(high, "different words") == "rag"
    assert route(high - 0.01, "different words") == "chat"
    assert route(low, "astronomy telescope") == "rag"
    assert route(low - 0.01, "astronomy telescope") == "chat"


def test_ask_can_call_chat_completion_off_the_main_thread(
    pipeline: RagPipeline, monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps({"choices": [{"message": {"content": _ANSWER}}]}).encode()
    opener = SimpleNamespace(open=lambda request, timeout: io.BytesIO(payload))
    monkeypatch.setattr(answering.urllib.request, "build_opener", lambda *args: opener)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(
            answering.ask, _QUESTION, pipeline.repo_root, dataset_dir=pipeline.dataset_dir,
            model_name=pipeline.effective_embedding_model, embedder=pipeline._embedder,
            chat_base_url="http://127.0.0.1:8081/v1", chat_model="stub", prompt_style="natural",
        ).result(timeout=5)
    assert result["answer"] == _ANSWER


def test_cli_info_precedence_and_secret_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    config = tmp_path / "rag.toml"
    config.write_text('retrieval_mode = "dense"\nreranker = "fastembed"\nembedding_dim = 32\n', encoding="utf-8")
    monkeypatch.setenv("NEXTLAB_DATASET_DIR", str(tmp_path / "configured-export"))
    monkeypatch.setenv("NEXTLAB_RAG_API_KEY", "test-secret")
    monkeypatch.setenv("NEXTLAB_RETRIEVAL_MODE", "bm25")
    monkeypatch.setenv("NEXTLAB_NO_RERANK", "1")
    assert main(["info", "--config", str(config), "--repo-root", str(tmp_path), "--retrieval-mode", "hybrid", "--json"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["retrieval_mode"] == "hybrid"
    assert output["reranker"] == "none"
    assert output["dataset_dir"] == str(tmp_path / "configured-export")
    assert output["config"]["api_key"] == "[REDACTED]"
    assert output["config"]["embedding_dim"] == 32


def test_invalid_config_and_cross_encoder_int8_rejection(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="retrieval_mode"):
        RagConfig(retrieval_mode="other")
    with pytest.raises(ConfigError, match="candidate_limit"):
        RagConfig(top_k=20, candidate_limit=10)
    with pytest.raises(RagConfigError, match="must not be loaded"):
        build_reranker(RagConfig(reranker="cross_encoder", rerank_model="BAAI/bge-reranker-v2-m3-int8"), tmp_path)
    with pytest.raises(ValueError, match="retrieval_mode"):
        NextLabAssistant(tmp_path, StubBackend(), retrieval_mode="other")


def test_sse_stream_error_does_not_leak_raw_server_message() -> None:
    import time
    from nextlab_rag.chat import _iter_sse_contents

    stream = io.BytesIO(b'data: {"error": {"message": "RAW_SECRET_PAYLOAD"}}\n')
    with pytest.raises(RagError) as exc_info:
        list(_iter_sse_contents(stream, deadline=time.monotonic() + 5.0))
    assert "RAW_SECRET_PAYLOAD" not in str(exc_info.value)


def test_ask_with_non_string_backend_model_is_json_serializable(tmp_path: Path) -> None:
    backend = SimpleNamespace(name="hf-full", model=object(), generate=lambda *args, **kwargs: _ANSWER)
    result = answering.ask(
        _QUESTION, tmp_path,
        retrieved_hits=[{"doc_id": "indigo", "chunk_id": "indigo", "passage_text": "Indigo River opened in Tempe in 2022."}],
        backend=backend,
    )
    assert result["model"] == "hf-full"
    serialized = json.loads(json.dumps(result))
    assert serialized["model"] == "hf-full"


def test_cli_explicit_backend_ignores_conflicting_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    openai_cfg = tmp_path / "openai.toml"
    openai_cfg.write_text('base_url = "https://old.invalid/v1"\napi_key = "OLD_KEY"\n', encoding="utf-8")
    monkeypatch.setenv("NEXTLAB_MODEL_PATH", str(tmp_path / "env-weights"))
    monkeypatch.delenv("NEXTLAB_RAG_BASE_URL", raising=False)
    monkeypatch.delenv("NEXTLAB_RAG_API_KEY", raising=False)

    assert main(["info", "--config", str(openai_cfg), "--repo-root", str(tmp_path), "--backend", "openai", "--json"]) == 0
    out_openai = json.loads(capsys.readouterr().out)
    assert out_openai["config"]["base_url"] == "https://old.invalid/v1"
    assert out_openai["config"]["api_key"] == "[REDACTED]"
    assert out_openai["config"]["model_path"] is None

    monkeypatch.setenv("NEXTLAB_RAG_BASE_URL", "https://new.invalid/v1")
    assert main(["info", "--config", str(openai_cfg), "--repo-root", str(tmp_path), "--backend", "openai", "--json"]) == 0
    out_cross = json.loads(capsys.readouterr().out)
    assert out_cross["config"]["base_url"] == "https://new.invalid/v1"
    assert out_cross["config"]["api_key"] is None
    assert out_cross["config"]["model_path"] is None

    hf_cfg = tmp_path / "hf.toml"
    hf_cfg.write_text(f'model_path = "{tmp_path / "file-weights"}"\n', encoding="utf-8")
    monkeypatch.delenv("NEXTLAB_MODEL_PATH", raising=False)
    monkeypatch.setenv("NEXTLAB_RAG_BASE_URL", "https://new.invalid/v1")
    monkeypatch.setenv("NEXTLAB_RAG_API_KEY", "ENV_KEY")

    assert main(["info", "--config", str(hf_cfg), "--repo-root", str(tmp_path), "--backend", "hf", "--json"]) == 0
    out_hf = json.loads(capsys.readouterr().out)
    assert out_hf["config"]["model_path"] == str(tmp_path / "file-weights")
    assert out_hf["config"]["base_url"] is None
    assert out_hf["config"]["api_key"] is None
