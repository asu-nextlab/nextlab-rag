import json
import os
import subprocess
import sys

import pytest

from demo.app import (
    REPO,
    ChatResponse,
    build_ui,
    header_html,
    load_question_banks,
    resolve_demo_config,
    sources_panel,
    status_html,
)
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


def test_resolve_config_cli_does_not_import_gradio():
    script = """
import runpy
import sys

sys.modules["gradio"] = None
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


def test_header_html_uses_active_settings(tmp_path):
    rendered = header_html(
        "OpenAI-compatible endpoint",
        model_label="<custom model>",
        retrieval_mode="bm25",
        rag_dir=tmp_path / "index",
        title="Custom assistant",
    )
    for value in ("Custom assistant", "&lt;custom model&gt;", "OpenAI-compatible endpoint", "bm25", str(tmp_path)):
        assert value in rendered


def test_status_and_sources():
    response = ChatResponse(
        text="An answer [S1]",
        route="rag",
        reason="test",
        sources=[{
            "id": "S1",
            "title": "<report>",
            "canonical_url": "https://example.com/report",
            "passage_text": "Evidence here",
            "score": 0.53,
        }],
        cited_ids=["S1"],
        retrieval_query="Question",
        abstained=False,
        citation_validation=None,
        elapsed_seconds=0.2,
        backend_name="stub",
    )
    status = status_html(response, "auto")
    assert "Next Lab RAG" in status
    assert "1 source, cited S1" in status
    assert "0.2s" in status
    sources = sources_panel(response)
    assert "&lt;report&gt;" in sources
    assert 'href="https://example.com/report"' in sources
    assert "Evidence here" in sources
    assert 'class="cite-pill"' in sources
    response.sources[0]["canonical_url"] = "javascript:alert(1)"
    assert "javascript:" not in sources_panel(response)
    response.sources = []
    assert "No Next Lab sources" in sources_panel(response)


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


def test_build_ui_and_keep_conversations_separate(tmp_path):
    gradio = pytest.importorskip("gradio")

    class StubBackend:
        name = "stub"

        def stream(self, messages, **kwargs):
            yield "Test reply"

    config = resolve_demo_config(["--title", "Fixture assistant", "--retrieval-mode", "dense"], {})
    backend = StubBackend()
    pipeline = RagPipeline(config.rag_config(), backend=backend)
    ui = build_ui(pipeline, backend=backend, config=config, question_bank_root=tmp_path)
    assert isinstance(ui, gradio.Blocks)
    assert ui.title == "Fixture assistant"
    assert any(
        component["props"].get("value") == "No local question banks found."
        for component in ui.config["components"]
    )

    respond = next(event.fn for event in ui.fns.values() if event.api_name == "respond")
    first = list(respond("First", [], None, "chat", "natural", "dense", False))[-1]
    second = list(respond("Second", [], None, "chat", "natural", "bm25", False))[-1]
    assert first[0][-1]["content"] == "Test reply"
    assert first[1] is not second[1]
    assert first[1].history[0].content == "First"
    assert second[1].history[0].content == "Second"
    assert second[1].retrieval_mode == "bm25"
