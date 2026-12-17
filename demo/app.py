#!/usr/bin/env python3
"""Launch the Next Lab web demo."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from demo.service import DemoService, load_question_banks  # noqa: E402, F401
from nextlab.config import (  # noqa: E402
    ConfigError,
    load_config_file,
    merge_config,
    parse_bool_env,
    redact_secrets,
    resolve_backend_layers,
)
from nextlab.rag.adapters import build_rag_backend  # noqa: E402
from nextlab.rag.interfaces import EMBEDDER_NAMES, RETRIEVAL_MODES, RagConfig  # noqa: E402
from nextlab.rag.pipeline import RagPipeline  # noqa: E402
from nextlab_rag.chat import (  # noqa: E402
    DEFAULT_CHAT_MODEL_NAME,
    DEFAULT_LLAMA_PORT,
    ChatBackend,
    ChatResponse,  # noqa: F401
    probe_openai_server,
)
from nextlab_rag.indexing import EMBEDDING_MODEL  # noqa: E402


@dataclass
class DemoConfig:
    host: str = "127.0.0.1"
    port: int = 7860
    llama_port: int = DEFAULT_LLAMA_PORT
    dataset_dir: Path = REPO / "dataset"
    rag_dir: Path = REPO / ".rag"
    retrieval_mode: str = "hybrid"
    embedder: str = "fastembed"
    embedding_model: str = EMBEDDING_MODEL
    embedding_dim: int = 384
    base_url: str | None = None
    model: str = DEFAULT_CHAT_MODEL_NAME
    api_key: str | None = field(default=None, repr=False)
    model_path: Path | None = None
    top_k: int = 5
    load_in_4bit: bool = False
    enable_thinking: bool = False
    rerank: bool = False
    no_auto_llama: bool = False
    skip_llama_probe: bool = False
    title: str = "Next Lab Assistant"

    def __post_init__(self) -> None:
        self.port = _validate_port("port", self.port)
        self.llama_port = _validate_port("llama_port", self.llama_port)
        for name in ("host", "model", "title", "base_url"):
            value = getattr(self, name)
            if value is None and name == "base_url":
                continue
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"{name} must be a non-empty string")
            setattr(self, name, value.strip())
        for name in ("rerank", "no_auto_llama", "skip_llama_probe"):
            if type(getattr(self, name)) is not bool:
                raise ConfigError(f"{name} must be a boolean")
        for name in ("dataset_dir", "rag_dir", "model_path"):
            value = getattr(self, name)
            if value is None and name == "model_path":
                continue
            if not isinstance(value, Path):
                raise ConfigError(f"{name} must be a path")
            setattr(self, name, value.expanduser().resolve())
        self.rag_config()

    @property
    def local_base_url(self) -> str:
        return f"http://127.0.0.1:{self.llama_port}/v1"

    @property
    def needs_llama_auto(self) -> bool:
        return not (self.base_url or self.model_path or self.no_auto_llama or self.skip_llama_probe)

    def rag_config(self, *, base_url: str | None = None) -> RagConfig:
        return RagConfig(
            repo_root=REPO,
            dataset_dir=self.dataset_dir,
            rag_dir=self.rag_dir,
            embedder=self.embedder,
            embedding_model=self.embedding_model,
            embedding_dim=self.embedding_dim,
            retrieval_mode=self.retrieval_mode,
            reranker="cross_encoder" if self.rerank else "none",
            top_k=self.top_k,
            base_url=base_url or self.base_url,
            model=self.model,
            api_key=self.api_key,
            model_path=self.model_path,
            load_in_4bit=self.load_in_4bit,
            enable_thinking=self.enable_thinking,
        )

    def summary(self) -> dict:
        return redact_secrets(
            {
                "needs_llama_auto": self.needs_llama_auto,
                "llama_port": self.llama_port,
                "base_url": self.base_url,
                "model": self.model,
                "model_path": str(self.model_path) if self.model_path else None,
                "rag_dir": str(self.rag_dir),
                "dataset_dir": str(self.dataset_dir),
                "retrieval_mode": self.retrieval_mode,
                "host": self.host,
                "port": self.port,
            }
        )


def _validate_port(name: str, value: int | str) -> int:
    if type(value) not in (int, str):
        raise ConfigError(f"{name} must be an integer between 1 and 65535")
    try:
        port = int(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer between 1 and 65535") from exc
    if not 1 <= port <= 65535:
        raise ConfigError(f"{name} must be between 1 and 65535")
    return port


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Next Lab chat and RAG demo", allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="TOML or JSON configuration file")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--llama-port", type=int)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--rag-dir", type=Path)
    parser.add_argument("--retrieval-mode", choices=RETRIEVAL_MODES)
    parser.add_argument("--embedder", choices=EMBEDDER_NAMES)
    parser.add_argument("--embedding-model")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--4bit", dest="load_in_4bit", action="store_true", default=None)
    parser.add_argument("--thinking", dest="enable_thinking", action="store_true", default=None)
    parser.add_argument("--rerank", dest="rerank", action="store_true", default=None)
    parser.add_argument("--no-rerank", dest="rerank", action="store_false")
    parser.add_argument("--title")
    parser.add_argument("--resolve-config", action="store_true", help="Print resolved launch settings as JSON")
    return parser


def _resolve_config(args: argparse.Namespace, env: Mapping[str, str]) -> DemoConfig:
    file_path = args.config or env.get("NEXTLAB_DEMO_CONFIG")
    file_data = load_config_file(Path(file_path).expanduser(), section="demo") if file_path else {}

    def env_value(name: str) -> str | None:
        return env.get(name, "").strip() or None

    env_overrides = {
        "host": env_value("NEXTLAB_HOST"),
        "port": env_value("PORT"),
        "llama_port": env_value("NEXTLAB_LLAMA_PORT"),
        "dataset_dir": env_value("NEXTLAB_DATASET_DIR"),
        "rag_dir": env_value("NEXTLAB_RAG_DIR"),
        "retrieval_mode": env_value("NEXTLAB_RETRIEVAL_MODE"),
        "base_url": env_value("NEXTLAB_RAG_BASE_URL"),
        "model": env_value("NEXTLAB_RAG_MODEL"),
        "api_key": env_value("NEXTLAB_RAG_API_KEY"),
        "model_path": env_value("NEXTLAB_MODEL_PATH") or env_value("NEXTLAB_ADAPTER"),
        "rerank": False if parse_bool_env("NEXTLAB_NO_RERANK", env) else parse_bool_env("NEXTLAB_RERANK", env),
        "no_auto_llama": parse_bool_env("NEXTLAB_NO_AUTO_LLAMA", env),
        "skip_llama_probe": parse_bool_env("NEXTLAB_SKIP_LLAMA_PROBE", env),
    }
    cli_overrides = {key: value for key, value in vars(args).items() if key not in {"config", "resolve_config"}}

    # Select the backend from the highest layer that names an endpoint or weights,
    # and prevent a new endpoint origin from inheriting credentials from a lower layer.
    resolve_backend_layers((file_data, env_overrides, cli_overrides))

    return merge_config(DemoConfig, file_data=file_data, env_overrides=env_overrides, cli_overrides=cli_overrides)


def resolve_demo_config(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> DemoConfig:
    return _resolve_config(_parser().parse_args(argv), os.environ if env is None else env)


def describe_backend(backend: ChatBackend, config: DemoConfig) -> tuple[str, str]:
    name = getattr(backend, "name", "unknown")
    if name == "openai":
        return "OpenAI-compatible endpoint", str(getattr(backend, "model", config.model))
    if name.startswith("hf-"):
        label = "Hugging Face LoRA" if name == "hf-lora" else "Hugging Face"
        return label, str(getattr(backend, "model_path", config.model_path or config.model))
    return name, config.model


def build_service(
    pipeline: RagPipeline,
    *,
    backend: ChatBackend,
    config: DemoConfig,
    question_bank_root: Path = REPO,
) -> DemoService:
    backend_label, model_label = describe_backend(backend, config)
    return DemoService(
        pipeline,
        backend_label=backend_label,
        model_label=model_label,
        title=config.title,
        retrieval_mode=config.retrieval_mode,
        rerank=config.rerank,
        question_bank_root=question_bank_root,
    )


def build_server(
    pipeline: RagPipeline,
    *,
    backend: ChatBackend,
    config: DemoConfig,
    question_bank_root: Path = REPO,
    host: str | None = None,
    port: int | None = None,
):
    from demo.server import create_server

    service = build_service(
        pipeline,
        backend=backend,
        config=config,
        question_bank_root=question_bank_root,
    )
    return create_server(
        service,
        host=config.host if host is None else host,
        port=config.port if port is None else port,
    )


def warmup_demo(pipeline: RagPipeline, backend: ChatBackend, *, rerank: bool) -> None:
    try:
        pipeline.warmup(warmup_reranker=rerank)
    except Exception as exc:
        print(f"Retrieval warmup failed: {exc}", file=sys.stderr, flush=True)

    warm_backend = getattr(backend, "warmup", None)
    if callable(warm_backend):
        warm_backend()


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        config = _resolve_config(args, os.environ)
    except ConfigError as exc:
        parser.error(str(exc))
    if args.resolve_config:
        print(json.dumps(config.summary(), separators=(",", ":")))
        return 0

    base_url = config.base_url
    if not (base_url or config.model_path or config.skip_llama_probe):
        if probe_openai_server(config.local_base_url):
            base_url = config.local_base_url

    rag_config = config.rag_config(base_url=base_url)
    backend = build_rag_backend(rag_config)
    pipeline = RagPipeline(rag_config, backend=backend)
    backend_label, model_label = describe_backend(backend, config)
    print(f"Backend: {backend_label} ({model_label})", flush=True)
    warmup_demo(pipeline, backend, rerank=config.rerank)

    server = build_server(pipeline, backend=backend, config=config)

    def _request_shutdown(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    previous_sigterm = signal.signal(signal.SIGTERM, _request_shutdown)
    try:
        print(f"Demo running at http://{config.host}:{config.port}", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
