import json
import os
import subprocess
import sys
import threading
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
