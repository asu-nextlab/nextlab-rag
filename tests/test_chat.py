from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import Mock, call

import pytest

from nextlab_rag import __main__ as cli
from nextlab_rag import chat as chat_mod
from nextlab_rag.answering import ABSTENTION_TEXT
from nextlab_rag.chat import (
    CONVERSATIONAL_RAG_SYSTEM,
    GENERAL_CHAT_SYSTEM,
    NATURAL_REFUSAL_TEXT,
    ChatTurn,
    LocalCrossEncoderReranker,
    LocalHFChatBackend,
    NextLabAssistant,
    OpenAIChatBackend,
    build_backend,
    build_chat_messages,
    build_rag_messages,
    contextualize_query,
    decide_route,
    detect_model_kind,
    finalize_rag_answer,
    probe_openai_server,
    resolve_model_path,
    strip_thinking,
)
from nextlab_rag.errors import RagConfigError, RagError


def _sample_hit(
    chunk_id: str,
    doc_id: str,
    text: str,
    *,
    title: str = "Next Lab Overview",
    score: float = 0.55,
    url: str = "https://nextlab.asu.edu/overview",
    full_chunk_text: str | None = None,
) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "passage_text": text,
        "passage_start_char": 0,
        "passage_end_char": len(text),
        "score": score,
        "rerank_score": None,
        "chunk": {
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "text": full_chunk_text if full_chunk_text is not None else text,
            "title": title,
            "section_heading": "Overview",
        },
        "document": {
            "doc_id": doc_id,
            "title": title,
            "canonical_url": url,
        },
        "provenance": {"doc_id": doc_id},
        "review_correction_ids": [],
        "review_corrections": [],
        "review_uncertainties": [],
    }


def _sample_sources() -> list[dict[str, Any]]:
    return [
        {
            "id": "S1",
            "chunk_id": "d1-c1",
            "doc_id": "d1",
            "title": "Next Lab Overview",
            "canonical_url": "https://nextlab.asu.edu/overview",
            "passage_text": "Next Lab is an ASU innovation studio led by executive director Dan Munnerley.",
            "chunk": {"text": "HUGE FULL CHUNK " * 500},
            "review_corrections": [],
            "review_uncertainties": [],
        },
        {
            "id": "S2",
            "chunk_id": "d2-c1",
            "doc_id": "d2",
            "title": "Student Studio Associates",
            "canonical_url": "https://nextlab.asu.edu/students",
            "passage_text": "Students participate as student studio associates organized into skill guilds.",
            "chunk": {"text": "ANOTHER HUGE CHUNK " * 500},
            "review_corrections": [],
            "review_uncertainties": [],
        },
    ]


class _FakeBackend:
    def __init__(self, responses: list[str] | None = None, *, enable_thinking: bool = False) -> None:
        self.name = "fake"
        self.enable_thinking = enable_thinking
        self._responses = list(responses or ["Hello!"])
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> str:
        return "".join(
            self.stream(messages, temperature=temperature, top_p=top_p, max_tokens=max_tokens)
        )

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> Iterator[str]:
        self.calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            }
        )
        text = self._responses.pop(0) if self._responses else "ok"
        mid = max(1, len(text) // 2)
        yield text[:mid]
        if text[mid:]:
            yield text[mid:]


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def test_decide_route_forced_modes() -> None:
    d_chat = decide_route("What is Next Lab at ASU?", [], mode="chat")
    assert d_chat.route == "chat"
    assert d_chat.reason == "forced_chat"

    d_rag = decide_route("Hey!", [], mode="rag")
    assert d_rag.route == "rag"
    assert d_rag.reason == "forced_rag"
    assert d_rag.retrieval_query == "Hey!"

    with pytest.raises(ValueError):
        decide_route("hi", [], mode="invalid")


def test_decide_route_auto_casual_coding_and_nextlab() -> None:
    d1 = decide_route("Hey! What can you help me with?", [], mode="auto")
    assert d1.route == "chat"
    assert d1.reason == "casual_chat"

    d2 = decide_route("Explain how BM25 differs from vector search", [], mode="auto")
    assert d2.route == "chat"
    assert d2.reason == "general_or_coding"

    d3 = decide_route("What is Next Lab at ASU and who leads it?", [], mode="auto")
    assert d3.route == "rag"
    assert d3.reason == "nextlab_entity"

    d4 = decide_route("What hourly wage do Zoom Fellows receive?", [], mode="auto")
    assert d4.route == "rag"
    assert d4.reason == "nextlab_entity"


def test_decide_route_auto_followups_and_topic_switch() -> None:
    rag_history = [
        ChatTurn("user", "What is Next Lab at ASU and who leads it?", route="rag"),
        ChatTurn("assistant", "Next Lab is led by Dan Munnerley [S1].", route="rag"),
    ]
    d_follow = decide_route("How do students get involved in it?", rag_history, mode="auto")
    assert d_follow.route == "rag"
    assert d_follow.reason == "rag_followup"
    assert d_follow.retrieval_query is not None
    assert "Next Lab" in d_follow.retrieval_query

    # Standalone coding prompt right after a RAG turn must still route to chat.
    d_code = decide_route("Write a 3-line bash loop to list .jsonl files", rag_history, mode="auto")
    assert d_code.route == "chat"
    assert d_code.reason == "general_or_coding"

    # Follow-up after a general chat turn must NOT hijack into RAG even when a retriever returns a strong hit.
    chat_history = [
        ChatTurn("user", "Explain how BM25 differs from vector search", route="chat"),
        ChatTurn("assistant", "BM25 counts term frequencies while vector search compares embeddings.", route="chat"),
    ]
    strong_hit = _sample_hit("c-hijack", "d-hijack", "Next Lab overview.", score=0.55)
    d_chat_follow = decide_route(
        "Tell me more about that", chat_history, mode="auto", retriever=lambda q: [strong_hit]
    )
    assert d_chat_follow.route == "chat"
    assert d_chat_follow.reason == "chat_followup"

    # Follow-up after RAG -> coding must stay chat even with a strong retriever hit.
    rag_then_code = rag_history + [
        ChatTurn("user", "Write a 3-line bash loop to list .jsonl files", route="chat"),
        ChatTurn("assistant", "for f in *.jsonl; do echo \"$f\"; done", route="chat"),
    ]
    d_code_follow = decide_route(
        "Can you make it recursive?", rag_then_code, mode="auto", retriever=lambda q: [strong_hit]
    )
    assert d_code_follow.route == "chat"
    assert d_code_follow.reason == "chat_followup"


def test_decide_route_retrieval_gate() -> None:
    strong_hit = _sample_hit("c1", "d1", "XR prototypes built in Phoenix.", score=0.50)
    d_strong = decide_route("XR prototypes in Phoenix", [], mode="auto", retriever=lambda q: [strong_hit])
    assert d_strong.route == "rag"
    assert d_strong.reason == "retrieval_gate"
    assert d_strong.hits == [strong_hit]

    overlap_hit = _sample_hit(
        "c2", "d2", "Digital twin campus sandbox for spatial robotics experiments.", score=0.33
    )
    d_overlap = decide_route("campus sandbox spatial robotics", [], mode="auto", retriever=lambda q: [overlap_hit])
    assert d_overlap.route == "rag"
    assert d_overlap.reason == "retrieval_gate"

    weak_hit = _sample_hit("c3", "d3", "Completely unrelated cafeteria hours.", score=0.18)
    d_weak = decide_route("quarterly astronomy telescope schedule", [], mode="auto", retriever=lambda q: [weak_hit])
    assert d_weak.route == "chat"
    assert d_weak.reason == "below_retrieval_gate"


# ---------------------------------------------------------------------------
# Multi-turn query contextualization
# ---------------------------------------------------------------------------


def test_contextualize_query_keeps_standalone_and_expands_followup() -> None:
    history = [
        ChatTurn("user", "What is Next Lab at ASU and who leads it?", route="rag"),
        ChatTurn("assistant", "Next Lab is led by Dan Munnerley.", route="rag"),
        ChatTurn("user", "What hourly wage do Zoom Fellows receive?", route="rag"),
        ChatTurn("assistant", NATURAL_REFUSAL_TEXT, route="rag"),
    ]
    standalone = contextualize_query("What did students build in the EdgeAI guild?", history)
    assert standalone == "What did students build in the EdgeAI guild?"

    rag_only = history[:2]
    followup = contextualize_query("How do students get involved in it?", rag_only, max_chars=200)
    assert "Next Lab at ASU" in followup
    assert "How do students get involved in it?" in followup
    assert len(followup) <= 200

    # A NextLab question containing a self-referential pronoun ("it") after a pure chat turn
    # must NEVER pull the unrelated chat turn into its retrieval query.
    chat_only = [
        ChatTurn("user", "Explain how BM25 differs from vector search", route="chat"),
        ChatTurn("assistant", "BM25 is lexical while vector search uses embeddings.", route="chat"),
    ]
    clean_rag = contextualize_query("What is Next Lab at ASU and who leads it?", chat_only)
    assert clean_rag == "What is Next Lab at ASU and who leads it?"
    assert "BM25" not in clean_rag

    # Even a pure pronoun follow-up ignores prior chat-only turns when no RAG context exists.
    assert contextualize_query("How do students get involved in it?", chat_only) == "How do students get involved in it?"


# ---------------------------------------------------------------------------
# Prompt builders & answer finalization
# ---------------------------------------------------------------------------


def test_build_messages_uses_bounded_passages_and_history() -> None:
    history = [ChatTurn("user", f"u{i}") for i in range(10)]
    chat_msgs = build_chat_messages("hello", history, max_history_turns=4)
    assert chat_msgs[0] == {"role": "system", "content": GENERAL_CHAT_SYSTEM}
    assert len(chat_msgs) == 1 + 4 + 1
    assert chat_msgs[-1] == {"role": "user", "content": "hello"}

    sources = _sample_sources()
    rag_natural = build_rag_messages("Who leads Next Lab?", sources, [], rag_style="natural")
    assert rag_natural[0]["content"] == CONVERSATIONAL_RAG_SYSTEM
    assert "HUGE FULL CHUNK" not in rag_natural[-1]["content"]
    assert "Dan Munnerley" in rag_natural[-1]["content"]

    rag_terse = build_rag_messages("Who leads Next Lab?", sources, [], rag_style="terse")
    assert "HUGE FULL CHUNK" not in rag_terse[-1]["content"]
    assert "Dan Munnerley" in rag_terse[-1]["content"]


def test_finalize_rag_answer_natural_and_terse() -> None:
    sources = _sample_sources()

    # Natural multi-sentence reply with [S1, S2] normalization and thinking stripped.
    raw = (
        "<think>internal reasoning</think>"
        "Next Lab is an ASU innovation studio led by Dan Munnerley [S1]. "
        "Students join as studio associates organized into skill guilds [S1, S2][S99]."
    )
    text, cited, abstained, validation = finalize_rag_answer(
        raw, "What is Next Lab and how do students join?", sources, rag_style="natural"
    )
    assert not abstained
    assert "internal reasoning" not in text
    assert "[S99]" not in text
    assert "[S1][S2]" in text
    assert cited == ["S1", "S2"]
    assert validation["valid"] is True

    # Natural polite refusal preserved in plain English.
    polite = "The provided sources do not mention any hourly wage or stipend for Zoom Fellows at ASU."
    ref_text, ref_cited, ref_abstained, _ = finalize_rag_answer(
        polite, "What hourly wage do Zoom Fellows receive?", sources, rag_style="natural"
    )
    assert ref_abstained is True
    assert ref_cited == []
    assert ref_text == polite

    # Partially supported natural answer with valid citation + polite caveat stays grounded.
    mixed = "Next Lab is led by Dan Munnerley [S1]. The sources do not mention its budget."
    m_text, m_cited, m_abstained, _ = finalize_rag_answer(
        mixed, "Who leads Next Lab and what is its budget?", sources, rag_style="natural"
    )
    assert m_abstained is False
    assert m_cited == ["S1"]
    assert "[S1]" in m_text

    # Robotic NOT FOUND converted to natural refusal in natural style.
    nf_text, _, nf_abstained, _ = finalize_rag_answer(
        "NOT FOUND", "What is the budget?", sources, rag_style="natural"
    )
    assert nf_abstained is True
    assert nf_text == NATURAL_REFUSAL_TEXT

    # Uncited non-refusal natural answer is kept (not overwritten with a false refusal),
    # while citation validation honestly flags it as uncited.
    uncited_raw = "Next Lab is an ASU innovation studio led by Dan Munnerley."
    u_text, u_cited, u_abstained, u_val = finalize_rag_answer(
        uncited_raw, "What do you know about Next Lab?", sources, rag_style="natural"
    )
    assert u_abstained is False
    assert u_cited == []
    assert u_text == uncited_raw
    assert u_val["valid"] is False

    # Terse style uses eval abstention text.
    terse_nf, _, terse_abstained, _ = finalize_rag_answer(
        "NOT FOUND", "What is the budget?", sources, rag_style="terse"
    )
    assert terse_abstained is True
    assert terse_nf == ABSTENTION_TEXT

    # Target-only refusal guard triggers when question asks for actual/achieved but note only has target.
    target_sources = [
        {
            "id": "S1",
            "passage_text": "The program targeted 500 participants by 2025.",
            "review_corrections": [],
            "review_uncertainties": [],
        }
    ]
    t_text, _, t_abstained, _ = finalize_rag_answer(
        "The program had 500 participants [S1].",
        "How many participants were actually achieved?",
        target_sources,
        rag_style="natural",
    )
    assert t_abstained is True
    assert t_text == NATURAL_REFUSAL_TEXT


def test_strip_thinking() -> None:
    assert strip_thinking("<think>abc</think>Visible") == "Visible"
    assert strip_thinking("orphan thought</think>Final") == "Final"
    assert strip_thinking("Hello <think>unclosed") == "Hello"


# ---------------------------------------------------------------------------
# Model path resolution & reranker safety guard
# ---------------------------------------------------------------------------


def test_model_path_detection_and_env_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    full_dir = tmp_path / "full_model"
    full_dir.mkdir()
    (full_dir / "config.json").write_text("{}", encoding="utf-8")
    (full_dir / "model.safetensors").write_bytes(b"stub")
    assert detect_model_kind(full_dir) == "full"

    sharded_dir = tmp_path / "sharded_model"
    sharded_dir.mkdir()
    (sharded_dir / "config.json").write_text("{}", encoding="utf-8")
    (sharded_dir / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    assert detect_model_kind(sharded_dir) == "full"

    lora_dir = tmp_path / "lora_adapter"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (lora_dir / "adapter_model.safetensors").write_bytes(b"stub")
    assert detect_model_kind(lora_dir) == "lora"

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(RagConfigError):
        detect_model_kind(empty_dir)

    monkeypatch.setenv("NEXTLAB_MODEL_PATH", str(full_dir))
    monkeypatch.setenv("NEXTLAB_ADAPTER", str(lora_dir))
    assert resolve_model_path(repo_root=tmp_path) == full_dir.resolve()

    backend = build_backend(repo_root=tmp_path)
    assert isinstance(backend, LocalHFChatBackend)
    assert backend.kind == "full"

    monkeypatch.delenv("NEXTLAB_MODEL_PATH")
    assert resolve_model_path(repo_root=tmp_path) == lora_dir.resolve()


def test_local_cross_encoder_rejects_int8_v2_model() -> None:
    with pytest.raises(RagConfigError):
        LocalCrossEncoderReranker("BAAI/bge-reranker-v2-m3-int8")


@pytest.mark.parametrize("load_error", [None, OSError, TypeError])
def test_local_cross_encoder_local_first_warmup_and_defaults(
    monkeypatch: pytest.MonkeyPatch,
    load_error: type[Exception] | None,
) -> None:
    tokenizer = Mock(return_value={})
    model = Mock()
    model.to.return_value = model
    model.eval.return_value = model
    logits = model.return_value.logits.view(-1).float().cpu()
    logits.tolist.side_effect = [[0.5], [0.5] * 16, [0.5]]
    load_tokenizer = Mock(return_value=tokenizer)
    load_model = Mock(return_value=model)
    if load_error is not None:
        load_tokenizer.side_effect = [load_error(), tokenizer]
        load_model.side_effect = [load_error(), model]
    monkeypatch.setattr(chat_mod, "torch", SimpleNamespace(float32="float32"))
    monkeypatch.setattr(
        chat_mod,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
            AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=load_model),
        ),
    )

    reranker = LocalCrossEncoderReranker("mock-reranker", device="cpu")
    reranker.warmup()
    model.assert_called_once_with()
    tokenizer.assert_called_once_with(
        [("Next Lab", "Next Lab at ASU")],
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )

    texts = [f"Passage {i}" for i in range(17)]
    assert reranker.rerank("query", texts) == [0.5] * 17
    batches = tokenizer.call_args_list[1:]
    assert [len(batch.args[0]) for batch in batches] == [16, 1]
    assert [batch.kwargs["max_length"] for batch in batches] == [384, 384]

    tokenizer_loads = [call("mock-reranker", local_files_only=True)]
    model_loads = [call("mock-reranker", dtype="float32", local_files_only=True)]
    if load_error is not None:
        tokenizer_loads.append(call("mock-reranker"))
        model_loads.append(call("mock-reranker", dtype="float32"))
    assert load_tokenizer.call_args_list == tokenizer_loads
    assert load_model.call_args_list == model_loads

    with pytest.raises(ValueError, match="batch_size"):
        reranker.rerank("query", [], batch_size=0)
    with pytest.raises(ValueError, match="max_length"):
        reranker.rerank("query", texts, max_length=0)


# ---------------------------------------------------------------------------
# OpenAI HTTP backend & probe_openai_server
# ---------------------------------------------------------------------------


def _start_mock_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


def test_openai_backend_warmup() -> None:
    received: list[tuple[str, dict[str, Any]]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, body))
            self.send_response(200 if self.path == "/v1/chat/completions" else 503)
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":""}}]}')

    server, base = _start_mock_server(Handler)
    backend = OpenAIChatBackend(base + "/v1", "nextlab-test", timeout=1.0)
    try:
        assert backend.warmup() is True
        path, payload = received[0]
        assert path == "/v1/chat/completions"
        assert payload["stream"] is False
        assert payload["messages"] == [{"role": "user", "content": "hi"}]
        assert payload["temperature"] == 0.0
        assert payload["top_p"] == 1.0
        assert payload["max_tokens"] == 1
        assert OpenAIChatBackend(base + "/unavailable", "nextlab-test").warmup() is False
    finally:
        server.shutdown()
        server.server_close()

    assert backend.warmup(timeout=0.2) is False


@pytest.mark.parametrize("status_line", [b"", b"invalid status line\r\n"], ids=["closed", "invalid-status"])
def test_openai_backend_warmup_handles_invalid_http(status_line: bytes) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.wfile.write(status_line)

    server, base = _start_mock_server(Handler)
    try:
        backend = OpenAIChatBackend(base + "/v1", "nextlab-test", timeout=1.0)
        assert backend.warmup() is False
    finally:
        server.shutdown()
        server.server_close()


def test_openai_backend_generate_stream_retry_and_probe() -> None:
    received: list[dict[str, Any]] = []
    state = {"reject_first": True}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            received.append(body)
            if self.path == "/redirect/chat/completions":
                self.send_response(302)
                self.send_header("Location", "http://example.invalid/chat/completions")
                self.end_headers()
                return
            if state["reject_first"] and "chat_template_kwargs" in body:
                state["reject_first"] = False
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"unknown field"}')
                return
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    'data: {"choices":[{"delta":{"content":"<thi"}}]}\n\n',
                    'data: {"choices":[{"delta":{"content":"nk>secret</thi"}}]}\n\n',
                    'data: {"choices":[{"delta":{"content":"nk>Hello [S1]"}}]}\n\n',
                    "data: [DONE]\n\n",
                ]
                for event in events:
                    self.wfile.write(event.encode("utf-8"))
                    self.wfile.flush()
                return
            payload = json.dumps(
                {"choices": [{"message": {"content": "<think>hidden</think>Visible [S1]"}}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server, base = _start_mock_server(Handler)
    try:
        assert probe_openai_server(base + "/v1") is True
        assert probe_openai_server("http://127.0.0.1:1/v1", timeout=0.2) is False

        backend = OpenAIChatBackend(base + "/v1", "nextlab-test", timeout=5.0, enable_thinking=False)
        out = backend.generate([{"role": "user", "content": "hi"}], temperature=0.1, top_p=0.9, max_tokens=64)
        assert out == "Visible [S1]"
        assert len(received) == 2
        assert "chat_template_kwargs" in received[0]
        assert "chat_template_kwargs" not in received[1]

        streamed = "".join(
            backend.stream([{"role": "user", "content": "hi"}], temperature=0.1, top_p=0.9, max_tokens=64)
        )
        assert streamed == "Hello [S1]"

        # Cross-origin redirect blocked
        redirect_backend = OpenAIChatBackend(base + "/redirect", "nextlab-test", api_key="secret", timeout=5.0)
        with pytest.raises(RagError, match="cross-origin"):
            redirect_backend.generate(
                [{"role": "user", "content": "hi"}], temperature=0.1, top_p=0.9, max_tokens=64
            )
    finally:
        server.shutdown()
        server.server_close()

    with pytest.raises(RagConfigError):
        OpenAIChatBackend("http://user:pass@127.0.0.1:8081/v1", "m")
    with pytest.raises(RagConfigError):
        OpenAIChatBackend("http://127.0.0.1:8081/v1#frag", "m")
    with pytest.raises(RagConfigError):
        OpenAIChatBackend("ftp://127.0.0.1:8081/v1", "m")


def test_openai_backend_422_retry_and_timeout() -> None:
    import time as _time

    received: list[dict[str, Any]] = []
    state = {"reject_422": True}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            received.append(body)
            if self.path == "/slow/chat/completions":
                _time.sleep(0.4)
                self.send_response(200)
                self.end_headers()
                return
            if state["reject_422"] and "chat_template_kwargs" in body:
                state["reject_422"] = False
                self.send_response(422)
                self.end_headers()
                self.wfile.write(b'{"error":"unprocessable"}')
                return
            payload = json.dumps({"choices": [{"message": {"content": "Recovered [S1]"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server, base = _start_mock_server(Handler)
    try:
        backend = OpenAIChatBackend(base + "/v1", "nextlab-test", timeout=5.0)
        assert backend.generate([{"role": "user", "content": "hi"}], temperature=0.1, top_p=0.9, max_tokens=32) == "Recovered [S1]"
        assert len(received) == 2
        assert "chat_template_kwargs" in received[0]
        assert "chat_template_kwargs" not in received[1]

        slow_backend = OpenAIChatBackend(base + "/slow", "nextlab-test", timeout=0.1)
        with pytest.raises(RagError, match="timed out|failed"):
            slow_backend.generate([{"role": "user", "content": "hi"}], temperature=0.1, top_p=0.9, max_tokens=32)
    finally:
        server.shutdown()
        server.server_close()


def test_local_hf_backend_mocked_full_and_lora(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib
    import types
    import nextlab_rag.chat as chat_mod

    class _FakeTensor:
        def __init__(self, tokens: list[int]) -> None:
            self._tokens = tokens
            self.shape = (1, len(tokens))

        def to(self, device: str) -> "_FakeTensor":
            return self

        def __getitem__(self, item: Any) -> Any:
            if item == 0:
                return self._tokens
            return self._tokens[item]

    class _FakeBatch(dict):
        def to(self, device: str) -> "_FakeBatch":
            return self

    class _FakeTokenizer:
        eos_token_id = 2
        pad_token_id = None

        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> _FakeBatch:
            return _FakeBatch({"input_ids": _FakeTensor([10, 11])})

        def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
            return "<think>plan</think>Mocked HF answer [S1]"

    class _FakeModel:
        device = "cpu"

        def to(self, device: str) -> "_FakeModel":
            self.device = device
            return self

        def eval(self) -> "_FakeModel":
            return self

        def generate(self, **kwargs: Any) -> list[list[int]]:
            streamer = kwargs.get("streamer")
            if streamer is not None:
                streamer.put("<think>plan</think>")
                streamer.put("Streamed HF [S1]")
                streamer.end()
            return [[10, 11, 12, 13]]

    class _FakeStreamer:
        def __init__(self, tokenizer: Any, **kwargs: Any) -> None:
            self._items: list[str] = []

        def put(self, piece: str) -> None:
            self._items.append(piece)

        def end(self) -> None:
            pass

        def __iter__(self) -> Iterator[str]:
            return iter(self._items)

    loaded_calls: list[tuple[str, str]] = []
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        float32="float32",
        bfloat16="bfloat16",
        inference_mode=contextlib.nullcontext,
    )
    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(
            from_pretrained=lambda path, **kw: (loaded_calls.append(("tok", str(path))), _FakeTokenizer())[1]
        ),
        AutoModelForCausalLM=types.SimpleNamespace(
            from_pretrained=lambda path, **kw: (loaded_calls.append(("model", str(path))), _FakeModel())[1]
        ),
        TextIteratorStreamer=_FakeStreamer,
    )
    fake_peft = types.SimpleNamespace(
        PeftModel=types.SimpleNamespace(
            from_pretrained=lambda base, path: (loaded_calls.append(("peft", str(path))), base)[1]
        )
    )
    monkeypatch.setattr(chat_mod, "torch", fake_torch)
    monkeypatch.setattr(chat_mod, "transformers", fake_transformers)
    monkeypatch.setattr(chat_mod, "peft", fake_peft)

    full_dir = tmp_path / "full"
    full_dir.mkdir()
    (full_dir / "config.json").write_text("{}", encoding="utf-8")
    (full_dir / "model.safetensors").write_bytes(b"x")
    full_backend = LocalHFChatBackend(full_dir, device="cpu", enable_thinking=False)
    assert full_backend.generate([{"role": "user", "content": "hi"}], temperature=0.0, top_p=1.0, max_tokens=32) == "Mocked HF answer [S1]"
    assert "".join(full_backend.stream([{"role": "user", "content": "hi"}], temperature=0.6, top_p=0.9, max_tokens=32)) == "Streamed HF [S1]"
    assert any(kind == "model" and str(full_dir) in p for kind, p in loaded_calls)

    lora_dir = tmp_path / "lora"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (lora_dir / "adapter_model.safetensors").write_bytes(b"x")
    lora_backend = LocalHFChatBackend(lora_dir, device="cpu", enable_thinking=False)
    assert lora_backend.generate([{"role": "user", "content": "hi"}], temperature=0.0, top_p=1.0, max_tokens=32) == "Mocked HF answer [S1]"
    assert any(kind == "peft" and str(lora_dir) in p for kind, p in loaded_calls)


# ---------------------------------------------------------------------------
# NextLabAssistant multi-turn orchestration & reranking
# ---------------------------------------------------------------------------


def test_assistant_candidate_limit_defaults_to_at_least_top_k(tmp_path: Path) -> None:
    assistant = NextLabAssistant(tmp_path, _FakeBackend(), top_k=25)
    assert assistant.candidate_limit == 25

    with pytest.raises(ValueError, match="candidate_limit must be at least top_k"):
        NextLabAssistant(tmp_path, _FakeBackend(), top_k=25, candidate_limit=10)


def test_assistant_warmup_and_rerank_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    embedder = object()
    warmed_embedder = object()
    warm_index = Mock(return_value=warmed_embedder)
    monkeypatch.setattr(chat_mod.indexing_mod, "warm_search_index", warm_index, raising=False)
    reranker = Mock(spec=["warmup", "rerank"])
    reranker.rerank.return_value = [0.5, 0.8]
    assistant = NextLabAssistant(tmp_path, _FakeBackend(), embedder=embedder, reranker=reranker)

    assert assistant.candidate_limit == 20
    assistant.warmup(warmup_reranker=True)
    warm_index.assert_called_once_with(
        assistant.repo_root,
        rag_dir=assistant.rag_dir,
        model_name=assistant.embedding_model,
        embedder=embedder,
    )
    assert assistant._embedder is warmed_embedder
    reranker.warmup.assert_called_once_with()

    sources = _sample_sources()
    assert assistant._apply_rerank(sources, "query") == sources[::-1]
    reranker.rerank.assert_called_once_with(
        "query", [source["passage_text"] for source in sources], batch_size=16,
    )


def test_assistant_warmup_fallback_and_custom_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(chat_mod.indexing_mod, "warm_search_index", raising=False)
    embedder = object()
    load_embedder = Mock(return_value=embedder)
    monkeypatch.setattr(chat_mod, "_load_embedder", load_embedder)
    assistant = NextLabAssistant(tmp_path, _FakeBackend())
    assistant.warmup()
    assert assistant._embedder is embedder

    load_embedder.reset_mock()
    custom = NextLabAssistant(
        tmp_path, _FakeBackend(), search_fn=lambda query: [], reranker=lambda query, texts: [],
    )
    custom.warmup(warmup_reranker=True)
    load_embedder.assert_not_called()


def test_assistant_multiturn_chat_rag_followup_refusal_and_rerank(tmp_path: Path) -> None:
    hits = [
        _sample_hit("d1-c1", "d1", "Next Lab is led by Dan Munnerley at ASU.", score=0.55),
        _sample_hit("d2-c1", "d2", "Students join Next Lab as student studio associates in skill guilds.", score=0.48),
    ]
    queries_seen: list[str] = []

    def fake_search(query: str) -> list[dict[str, Any]]:
        queries_seen.append(query)
        return [dict(h) for h in hits]

    backend = _FakeBackend(
        responses=[
            "Hi! I can help with general questions, coding, or Next Lab info.",
            "Next Lab is an ASU studio led by Dan Munnerley [S1].",
            "Students get involved by joining as student studio associates in skill guilds [S2].",
            "The provided sources do not mention an hourly wage for Zoom Fellows.",
            "```bash\nfor f in *.jsonl; do echo \"$f\"; done\n```",
        ]
    )
    assistant = NextLabAssistant(
        tmp_path,
        backend,
        mode="auto",
        rag_style="natural",
        max_history_turns=3,
        search_fn=fake_search,
    )

    # 1. Casual greeting -> chat
    r1 = assistant.ask_turn("Hey! What can you help me with?")
    assert r1.route == "chat"
    assert r1.sources == []

    # 2. NextLab RAG -> rag
    deltas: list[str] = []
    r2 = None
    for delta, resp in assistant.stream_turn("What is Next Lab at ASU and who leads it?"):
        if delta:
            deltas.append(delta)
        if resp is not None:
            r2 = resp
    assert r2 is not None
    assert r2.route == "rag"
    assert r2.cited_ids == ["S1"]
    assert "".join(deltas) == r2.text

    # 3. Multi-turn follow-up -> rag with contextualized query
    r3 = assistant.ask_turn("How do students get involved in it?")
    assert r3.route == "rag"
    assert r3.reason == "rag_followup"
    assert r3.cited_ids == ["S2"]
    assert "Next Lab at ASU" in queries_seen[-1]

    # 4. Unanswerable NextLab -> rag polite refusal
    r4 = assistant.ask_turn("What hourly wage do Zoom Fellows receive?")
    assert r4.route == "rag"
    assert r4.abstained is True
    assert r4.cited_ids == []

    # 5. Coding prompt right after RAG -> chat
    r5 = assistant.ask_turn("Write a 3-line bash loop to list .jsonl files")
    assert r5.route == "chat"
    assert r5.sources == []
    assert len(assistant.history) <= 6  # bounded by max_history_turns * 2

    # 6. Reranker reorders and renumbers S1..S2
    reranked_backend = _FakeBackend(responses=["Students join as studio associates [S1]."])
    reranked_assistant = NextLabAssistant(
        tmp_path,
        reranked_backend,
        mode="rag",
        rerank=True,
        search_fn=fake_search,
        reranker=lambda q, texts: [0.1, 0.9],
    )
    r6 = reranked_assistant.ask_turn("How do students join Next Lab?")
    assert r6.sources[0]["doc_id"] == "d2"
    assert r6.sources[0]["id"] == "S1"
    assert r6.sources[0]["rerank_score"] == pytest.approx(0.9)

    assistant.clear()
    assert assistant.history == []
    assert assistant.last_response is None


# ---------------------------------------------------------------------------
# CLI chat subcommand
# ---------------------------------------------------------------------------


def test_cli_chat_parser_slash_commands_and_once_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "chat",
            "--mode",
            "rag",
            "--rag-style",
            "terse",
            "--top-k",
            "3",
            "--no-rerank",
            "--4bit",
            "--thinking",
            "--no-stream",
            "--once",
            "What is Next Lab?",
            "--json",
        ]
    )
    assert args.command == "chat"
    assert args.mode == "rag"
    assert args.rag_style == "terse"
    assert args.top_k == 3
    assert args.rerank is False
    assert args.load_in_4bit is True
    assert args.thinking is True
    assert args.no_stream is True
    assert args.once == "What is Next Lab?"
    assert args.json is True

    # Ensure existing commands still parse cleanly
    assert parser.parse_args(["search", "Next Lab"]).command == "search"
    assert parser.parse_args(["ask", "Next Lab"]).command == "ask"
    assert parser.parse_args(["index"]).command == "index"

    assistant = NextLabAssistant(
        tmp_path,
        _FakeBackend(["Hello from CLI!"]),
        mode="auto",
        search_fn=lambda q: [],
    )
    assert cli._handle_slash_command("/mode rag", assistant) is False
    assert assistant.mode == "rag"
    assert cli._handle_slash_command("/style terse", assistant) is False
    assert assistant.rag_style == "terse"
    assert cli._handle_slash_command("/rerank on", assistant) is False
    assert assistant.rerank is True
    assert cli._handle_slash_command("/rerank off", assistant) is False
    assert assistant.rerank is False
    assert cli._handle_slash_command("/sources", assistant) is False
    assert cli._handle_slash_command("/clear", assistant) is False
    assert cli._handle_slash_command("/help", assistant) is False
    assert cli._handle_slash_command("/quit", assistant) is True
    capsys.readouterr()

    # --once --json works cleanly
    assistant.set_mode("chat")
    once_args = parser.parse_args(["chat", "--mode", "chat", "--once", "Hi!", "--json"])
    code = cli._run_chat_cli(once_args, assistant=assistant)
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["text"] == "Hello from CLI!"
    assert payload["route"] == "chat"

    # --json without --once exits 2
    bad_args = parser.parse_args(["chat", "--json"])
    assert cli._run_chat_cli(bad_args, assistant=assistant) == 2
