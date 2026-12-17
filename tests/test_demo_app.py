import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from demo.app import (
    REPO,
    ChatResponse,
    build_server,
    build_service,
    load_question_banks,
    resolve_demo_config,
)
from demo.service import serialize_response
from nextlab.config import ConfigError
from nextlab.rag.pipeline import RagPipeline


def test_default_config():
    config = resolve_demo_config([], {})
    assert (config.host, config.port, config.llama_port) == ("127.0.0.1", 7860, 8081)
    assert config.dataset_dir == REPO / "dataset"
    assert config.rag_dir == REPO / ".rag"
    assert config.retrieval_mode == "hybrid"
    assert config.needs_llama_auto
    assert not config.rerank


@pytest.mark.parametrize("attached", (False, True))
def test_config_file_syntax(tmp_path, attached):
    path = tmp_path / "demo.toml"
    path.write_text('[demo]\nport = 7900\nretrieval_mode = "bm25"\n', encoding="utf-8")
    args = [f"--config={path}"] if attached else ["--config", str(path)]
    config = resolve_demo_config(args, {})
    assert config.port == 7900
    assert config.retrieval_mode == "bm25"


def test_env_and_cli_precedence(tmp_path):
    path = tmp_path / "demo.toml"
    path.write_text('port = 7900\nrerank = true\nretrieval_mode = "dense"\n', encoding="utf-8")
    env = {
        "NEXTLAB_DEMO_CONFIG": str(path),
        "NEXTLAB_HOST": "0.0.0.0",
        "PORT": "7901",
        "NEXTLAB_LLAMA_PORT": "8082",
        "NEXTLAB_DATASET_DIR": str(tmp_path / "dataset"),
        "NEXTLAB_RAG_DIR": str(tmp_path / "index"),
        "NEXTLAB_RETRIEVAL_MODE": "bm25",
        "NEXTLAB_RERANK": "true",
        "NEXTLAB_NO_RERANK": "1",
        "NEXTLAB_NO_AUTO_LLAMA": "on",
    }
    config = resolve_demo_config([], env)
    assert (config.host, config.port, config.llama_port) == ("0.0.0.0", 7901, 8082)
    assert config.dataset_dir == tmp_path / "dataset"
    assert config.rag_dir == tmp_path / "index"
    assert config.retrieval_mode == "bm25"
    assert not config.rerank
    assert not config.needs_llama_auto

    config = resolve_demo_config(["--port", "7902", "--retrieval-mode", "hybrid", "--rerank"], env)
    assert config.port == 7902
    assert config.retrieval_mode == "hybrid"
    assert config.rerank
    assert not resolve_demo_config(["--no-rerank"], {"NEXTLAB_RERANK": "1"}).rerank


def test_backend_at_highest_precedence_wins(tmp_path):
    path = tmp_path / "demo.json"
    weights = tmp_path / "weights"
    endpoint = "http://localhost:8123/v1"

    path.write_text(json.dumps({"model_path": str(weights), "model": "local-model"}), encoding="utf-8")
    config = resolve_demo_config(["--config", str(path), "--base-url", endpoint], {})
    assert config.base_url == endpoint
    assert config.model_path is None
    assert config.model == "local-model"
    assert not config.needs_llama_auto

    path.write_text(json.dumps({"base_url": endpoint}), encoding="utf-8")
    config = resolve_demo_config(["--config", str(path), "--model-path", str(weights)], {})
    assert config.model_path == weights
    assert config.base_url is None
    assert not config.needs_llama_auto

    env = {"NEXTLAB_DEMO_CONFIG": str(path), "NEXTLAB_ADAPTER": str(weights)}
    config = resolve_demo_config([], env)
    assert config.model_path == weights
    assert config.base_url is None

    env = {"NEXTLAB_RAG_BASE_URL": endpoint, "NEXTLAB_MODEL_PATH": str(weights)}
    config = resolve_demo_config(["--model-path", str(weights)], env)
    assert config.model_path == weights
    assert config.base_url is None


def test_unknown_config_key(tmp_path):
    path = tmp_path / "demo.toml"
    path.write_text("wrong_key = true\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown config keys: wrong_key"):
        resolve_demo_config(["--config", str(path)], {})


@pytest.mark.parametrize(
    ("args", "env", "message"),
    [
        (["--port", "0"], {}, "port must be between 1 and 65535"),
        (["--llama-port", "65536"], {}, "llama_port must be between 1 and 65535"),
        ([], {"PORT": "bogus"}, "port must be an integer"),
    ],
)
def test_invalid_port(args, env, message):
    with pytest.raises(ConfigError, match=message):
        resolve_demo_config(args, env)


def test_resolve_config_cli_stays_lightweight():
    script = """
import runpy
import sys

for blocked in ("gradio", "fastapi", "uvicorn", "torch", "transformers", "peft"):
    sys.modules[blocked] = None
runpy.run_path("demo/app.py", run_name="__main__")
"""
    env = {key: value for key, value in os.environ.items() if not key.startswith("NEXTLAB_") and key != "PORT"}
    completed = subprocess.run(
        [sys.executable, "-c", script, "--resolve-config", "--model", "custom", "--llama-port=8090"],
        cwd=REPO,
        env={**env, "NEXTLAB_RAG_API_KEY": "private-api-key"},
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert json.loads(completed.stdout) == {
        "needs_llama_auto": True,
        "llama_port": 8090,
        "base_url": None,
        "model": "custom",
        "model_path": None,
        "rag_dir": str(REPO / ".rag"),
        "dataset_dir": str(REPO / "dataset"),
        "retrieval_mode": "hybrid",
        "host": "127.0.0.1",
        "port": 7860,
    }
    assert "private-api-key" not in completed.stdout


def test_serialize_response_sanitizes_urls_and_marks_citations():
    response = ChatResponse(
        text="An answer [S1]",
        route="rag",
        reason="test",
        sources=[
            {
                "id": "S1",
                "title": "<report>",
                "canonical_url": "https://example.com/report",
                "passage_text": "Evidence   here",
                "score": 0.53123,
            },
            {
                "id": "S2",
                "title": "Unsafe link",
                "canonical_url": "javascript:alert(1)",
                "passage_text": "Second passage",
                "score": 0.21,
            },
        ],
        cited_ids=["S1"],
        retrieval_query="Question",
        abstained=False,
        citation_validation=None,
        elapsed_seconds=0.234,
        backend_name="stub",
    )
    payload = serialize_response(response, "auto")
    assert payload["route"] == "rag"
    assert payload["cited_ids"] == ["S1"]
    assert payload["elapsed_seconds"] == 0.23
    assert payload["sources"][0] == {
        "id": "S1",
        "title": "<report>",
        "url": "https://example.com/report",
        "score": 0.531,
        "snippet": "Evidence here",
        "cited": True,
    }
    assert payload["sources"][1]["url"] is None
    assert payload["sources"][1]["cited"] is False


def test_load_question_banks_with_missing_or_partial_data(tmp_path):
    assert load_question_banks(tmp_path) == {}
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "questions.v3.jsonl").write_text(
        '{"split":"dev","question":"First question"}\n'
        '{"split":"dev","question":null}\n'
        '{"split":"test","question":"A question from another split"}\n',
        encoding="utf-8",
    )
    assert load_question_banks(tmp_path) == {"Dev questions (v3)": ["First question"]}


def test_service_keeps_sessions_separate_and_resets(tmp_path):
    class StubBackend:
        name = "stub"

        def stream(self, messages, **kwargs):
            yield "Test "
            yield "reply"

    config = resolve_demo_config(["--title", "Fixture assistant", "--retrieval-mode", "dense"], {})
    backend = StubBackend()
    pipeline = RagPipeline(config.rag_config(), backend=backend)
    service = build_service(pipeline, backend=backend, config=config, question_bank_root=tmp_path)

    public = service.public_config()
    assert public["title"] == "Fixture assistant"
    assert public["defaults"]["retrieval_mode"] == "dense"
    assert public["eval_total"] == 0
    assert public["eval_questions"] == []
    assert len(public["suggestions"]) == 4

    first_events = list(service.stream_turn(None, "First", mode="chat", retrieval_mode="dense"))
    second_events = list(service.stream_turn(None, "Second", mode="chat", retrieval_mode="bm25"))

    first_sid = first_events[0][1]["session_id"]
    second_sid = second_events[0][1]["session_id"]
    assert first_sid != second_sid
    assert first_events[-1][0] == "done"
    assert first_events[-1][1]["text"] == "Test reply"

    first_session = service.get_session(first_sid)
    second_session = service.get_session(second_sid)
    assert first_session is not None and second_session is not None
    assert first_session is not second_session
    assert first_session.history[0].content == "First"
    assert second_session.history[0].content == "Second"
    assert second_session.retrieval_mode == "bm25"

    assert service.reset_session(first_sid) == {"reset": True, "cleared_existing": True}
    assert service.get_session(first_sid) is None


def test_http_server_serves_ui_config_and_sse_stream(tmp_path):
    class StubBackend:
        name = "stub"

        def stream(self, messages, **kwargs):
            yield "Hello "
            yield "world"

    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "questions.v3.jsonl").write_text(
        '{"split":"dev","question":"Sample eval question?"}\n',
        encoding="utf-8",
    )

    config = resolve_demo_config(["--title", "Next Lab Demo"], {})
    backend = StubBackend()
    pipeline = RagPipeline(config.rag_config(), backend=backend)
    server = build_server(
        pipeline,
        backend=backend,
        config=config,
        question_bank_root=tmp_path,
        host="127.0.0.1",
        port=0,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            html_body = resp.read().decode("utf-8")
            assert "Next Lab Assistant" in html_body
            assert "/assets/app.js" in html_body

        with urllib.request.urlopen(f"{base}/api/config", timeout=5) as resp:
            cfg = json.loads(resp.read().decode("utf-8"))
            assert cfg["title"] == "Next Lab Demo"
            assert cfg["eval_total"] == 1
            assert cfg["eval_questions"][0]["question"] == "Sample eval question?"

        req = urllib.request.Request(
            f"{base}/api/chat/stream",
            data=json.dumps({"message": "Hi there", "mode": "chat"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers["Content-Type"].startswith("text/event-stream")
            raw_stream = resp.read().decode("utf-8")

        events = []
        for block in raw_stream.strip().split("\n\n"):
            event_name = None
            data = None
            for line in block.splitlines():
                if line.startswith("event:"):
                    event_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data = json.loads(line.split(":", 1)[1].strip())
            events.append((event_name, data))

        assert events[0][0] == "start"
        session_id = events[0][1]["session_id"]
        deltas = [data["text"] for name, data in events if name == "delta"]
        assert "".join(deltas) == "Hello world"
        assert events[-1][0] == "done"
        assert events[-1][1]["text"] == "Hello world"

        reset_req = urllib.request.Request(
            f"{base}/api/sessions/reset",
            data=json.dumps({"session_id": session_id}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(reset_req, timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8")) == {"reset": True, "cleared_existing": True}

        bad_req = urllib.request.Request(
            f"{base}/api/chat/stream",
            data=json.dumps({"message": "   "}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_server_enforces_host_origin_content_type_and_framing(tmp_path):
    class StubBackend:
        name = "stub"

        def stream(self, messages, **kwargs):
            yield "ok"

    config = resolve_demo_config([], {})
    backend = StubBackend()
    pipeline = RagPipeline(config.rag_config(), backend=backend)
    server = build_server(
        pipeline,
        backend=backend,
        config=config,
        question_bank_root=tmp_path,
        host="127.0.0.1",
        port=0,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def raw_request(raw_bytes: bytes) -> tuple[int, str]:
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(raw_bytes)
            chunks = []
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
        text = b"".join(chunks).decode("utf-8", errors="replace")
        status_line = text.splitlines()[0]
        return int(status_line.split()[1]), text

    try:
        # DNS rebinding: foreign Host header rejected
        status, _ = raw_request(
            b"GET /api/config HTTP/1.1\r\nHost: evil.example:7860\r\nConnection: close\r\n\r\n"
        )
        assert status == 403

        # Cross-origin Origin header rejected
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/sessions/reset",
            body=b"{}",
            headers={
                "Content-Type": "application/json",
                "Origin": "https://evil.example",
            },
        )
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 403

        # Same-origin Origin header accepted
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/sessions/reset",
            body=b"{}",
            headers={
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{port}",
            },
        )
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 200

        # Non-JSON Content-Type rejected
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/sessions/reset",
            body=b"{}",
            headers={"Content-Type": "text/plain"},
        )
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 415

        # Transfer-Encoding rejected
        status, text = raw_request(
            f"POST /api/sessions/reset HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n".encode()
        )
        assert status == 501
        assert "Connection: close" in text

        # Duplicate Content-Length rejected
        status, text = raw_request(
            f"POST /api/sessions/reset HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            "Content-Type: application/json\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}".encode()
        )
        assert status == 400
        assert "Connection: close" in text

        # Oversized body rejected and closes connection
        status, text = raw_request(
            f"POST /api/sessions/reset HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            "Content-Type: application/json\r\nContent-Length: 999999\r\n\r\n{}".encode()
        )
        assert status == 413
        assert "Connection: close" in text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_active_session_is_pinned_and_cancellation_releases_lock(tmp_path):
    started_first = threading.Event()
    release_first = threading.Event()
    closed_first = threading.Event()

    class BlockingBackend:
        name = "stub"

        def stream(self, messages, **kwargs):
            user_text = messages[-1]["content"]
            if "block" in user_text:
                started_first.set()
                try:
                    yield "part1-streaming-chunk "
                    release_first.wait(timeout=5)
                    yield "part2-final"
                finally:
                    closed_first.set()
            else:
                yield "quick"

    config = resolve_demo_config([], {})
    backend = BlockingBackend()
    pipeline = RagPipeline(config.rag_config(), backend=backend)
    service = build_service(pipeline, backend=backend, config=config, question_bank_root=tmp_path)
    service._max_sessions = 1

    # Start turn 1 and consume its start + first delta so it stays active
    stream1 = service.stream_turn("s1", "block please", mode="chat")
    ev0 = next(stream1)
    assert ev0 == ("start", {"session_id": "s1"})
    assert started_first.wait(timeout=5)
    ev1 = next(stream1)
    assert ev1[0] == "delta"
    assert ev1[1]["text"].startswith("part1-streaming")

    # Starting turn 2 while s1 is active must NOT evict s1
    stream2 = service.stream_turn("s2", "hello", mode="chat")
    assert next(stream2) == ("start", {"session_id": "s2"})
    assert service.get_session("s1") is not None
    assert service.get_session("s2") is not None

    # Cancel turn 1 cleanly; turn 2 must finish without hanging
    release_first.set()
    stream1.close()
    assert closed_first.wait(timeout=5)

    rest2 = list(stream2)
    assert rest2[-1][0] == "done"
    assert rest2[-1][1]["text"] == "quick"

    # Wait briefly for worker finally blocks to unpin and evict idle oldest session
    deadline = time.monotonic() + 2.0
    while len(service._sessions) > 1 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(service._sessions) == 1


def test_frontend_markdown_parser_handles_partial_headings_and_query_links():
    if shutil.which("node") is None:
        pytest.skip("node not installed")

    script = r"""
const fs = require("node:fs");
const src = fs.readFileSync("demo/web/app.js", "utf8");
const start = src.indexOf("function escapeHtml(");
const end = src.indexOf("function setLayoutMode(");
const fn = new Function(src.slice(start, end) + "\nreturn { renderMarkdown };");
const { renderMarkdown } = fn();

// Previously caused an infinite loop on streamed partial headings or empty bullets
for (const sample of ["## ", "### ", "- ", "1. ", "## \nnext line"]) {
  renderMarkdown(sample, { enableCitations: true });
}

// Link query parameters must be escaped once, not twice
const html = renderMarkdown("See [docs](https://example.com/search?a=1&b=2) [S1].", { enableCitations: true });
if (!html.includes('href="https://example.com/search?a=1&amp;b=2"')) {
  throw new Error("Bad link href: " + html);
}
if (html.includes("&amp;amp;")) {
  throw new Error("Double-escaped ampersand: " + html);
}
if (!html.includes('data-cite="S1"')) {
  throw new Error("Missing citation button: " + html);
}
"""
    subprocess.run(["node", "-e", script], cwd=REPO, check=True, timeout=10)
