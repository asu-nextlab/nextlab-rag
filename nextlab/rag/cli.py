"""Run the RAG pipeline from the Next Lab CLI."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

from nextlab.config import load_config_file, merge_config, parse_bool_env, resolve_backend_layers

# Keep argparse choices available for help before importing the RAG stack.
BACKEND_NAMES = ("auto", "openai", "hf")
EMBEDDER_NAMES = ("fastembed", "hashing")
PROMPT_STYLES = ("qwen", "compact", "json", "natural")
RERANKER_NAMES = ("none", "cross_encoder", "fastembed")
RETRIEVAL_MODES = ("hybrid", "dense", "bm25")
VALID_MODES = ("auto", "rag", "chat")
VALID_RAG_STYLES = ("natural", "terse")

_ENV_FIELDS = {
    "dataset_dir": "NEXTLAB_DATASET_DIR",
    "rag_dir": "NEXTLAB_RAG_DIR",
    "retrieval_mode": "NEXTLAB_RETRIEVAL_MODE",
    "base_url": "NEXTLAB_RAG_BASE_URL",
    "model": "NEXTLAB_RAG_MODEL",
    "api_key": "NEXTLAB_RAG_API_KEY",
    "model_path": "NEXTLAB_MODEL_PATH",
}


def _read_env_config(file_data: dict[str, Any]) -> dict[str, Any]:
    overrides = {field: os.environ.get(name) or None for field, name in _ENV_FIELDS.items()}
    if overrides["model_path"] is None:
        overrides["model_path"] = os.environ.get("NEXTLAB_ADAPTER") or None
    if parse_bool_env("NEXTLAB_NO_RERANK") is True:
        overrides["reranker"] = "none"
    else:
        rerank = parse_bool_env("NEXTLAB_RERANK")
        if rerank is True:
            configured = file_data.get("reranker", "none")
            overrides["reranker"] = "cross_encoder" if configured == "none" else configured
        elif rerank is False:
            overrides["reranker"] = "none"
    return overrides


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nextlab rag", description="Build and query a local RAG index")
    subcommands = parser.add_subparsers(dest="command", required=True)
    index = subcommands.add_parser("index", help="build or resume the index")
    update = subcommands.add_parser("update", help="update the index and reuse existing embeddings")
    search = subcommands.add_parser("search", help="retrieve passages")
    ask = subcommands.add_parser("ask", help="answer a question using retrieved passages")
    chat = subcommands.add_parser("chat", help="start an interactive chat")
    info = subcommands.add_parser("info", help="show the resolved RAG configuration")
    for command in (index, update, search, ask, chat, info):
        command.add_argument("--config", type=Path, help="TOML or JSON configuration file")
        for flag in ("--repo-root", "--dataset-dir", "--rag-dir", "--model-path"):
            command.add_argument(flag, type=Path)
        for flag in ("--embedding-model", "--rerank-model", "--rerank-device", "--base-url", "--model"):
            command.add_argument(flag)
        for flag in ("--embedding-dim", "--top-k", "--candidate-limit", "--rerank-limit", "--max-per-doc"):
            command.add_argument(flag, type=int)
        command.add_argument("--embedder", choices=EMBEDDER_NAMES)
        command.add_argument("--retrieval-mode", choices=RETRIEVAL_MODES)
        command.add_argument("--backend", choices=BACKEND_NAMES)
        rerank_flags = command.add_mutually_exclusive_group()
        rerank_flags.add_argument("--reranker", choices=RERANKER_NAMES)
        rerank_flags.add_argument("--rerank", dest="reranker", action="store_const", const="cross_encoder")
        rerank_flags.add_argument("--no-rerank", dest="reranker", action="store_const", const="none")
        command.add_argument("--timeout", type=float)
        command.add_argument("--4bit", dest="load_in_4bit", action="store_true", default=None)
        command.add_argument("--thinking", dest="enable_thinking", action="store_true", default=None)
        command.add_argument("--json", action="store_true", help="write structured JSON")
    index.add_argument("--batch-size", type=int, default=32)
    update.add_argument("--batch-size", type=int, default=32)
    update.add_argument("--force-rebuild", action="store_true", help="embed every passage again")
    for command in (search, ask):
        command.add_argument("question", nargs="+", help="question to search for")
    search.add_argument("--text-query", help="override the BM25 query")
    ask.add_argument("--prompt-style", choices=PROMPT_STYLES)
    ask.add_argument("--clean", action=argparse.BooleanOptionalAction)
    chat.add_argument("--mode", choices=VALID_MODES, default="auto")
    chat.add_argument("--rag-style", choices=VALID_RAG_STYLES, default="natural")
    chat.add_argument("--once", metavar="TEXT", help="run one turn and exit")
    chat.add_argument("--no-stream", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "chat" and args.json and args.once is None:
        print("error: --json requires --once", file=sys.stderr)
        return 2

    try:
        from nextlab_rag.__main__ import _json, _print_answer, _print_search, _run_chat_cli
        from nextlab_rag.errors import RagError

        from .interfaces import RagConfig
        from .pipeline import RagPipeline
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        file_data = load_config_file(args.config, section="rag") if args.config else {}
        env_overrides = _read_env_config(file_data)
        cli_overrides = {field.name: getattr(args, field.name, None) for field in fields(RagConfig)}
        resolve_backend_layers((file_data, env_overrides, cli_overrides))
        config = merge_config(
            RagConfig, file_data=file_data, env_overrides=env_overrides, cli_overrides=cli_overrides,
        )
        pipeline = RagPipeline(config)
        if args.command == "info":
            description = pipeline.describe()
            if args.json:
                print(_json(description))
            else:
                for name, value in description.items():
                    if name != "config":
                        print(f"{name} = {value}")
        elif args.command == "index":
            manifest = pipeline.build_index(batch_size=args.batch_size)
            print(_json(manifest) if args.json else f"Indexed {manifest['passage_count']} passages in {pipeline.rag_dir}")
        elif args.command == "update":
            result = pipeline.update_index(batch_size=args.batch_size, force_rebuild=args.force_rebuild)
            if args.json:
                print(_json(result))
            elif result["changed"]:
                mode = result["mode"].replace("_", " ")
                print(f"Updated {result['passage_count']} passages in {pipeline.rag_dir} ({mode}). "
                      f"Reused {result['reused_passages']}, embedded {result['embedded_passages']}, "
                      f"removed {result['removed_passages']}.")
            else:
                print(f"Index is up to date with {result['passage_count']} passages in {pipeline.rag_dir}")
        elif args.command == "chat":
            assistant = pipeline.create_assistant(mode=args.mode, rag_style=args.rag_style)
            return _run_chat_cli(args, assistant=assistant)
        elif args.command == "search":
            hits = pipeline.search(" ".join(args.question), text_query=args.text_query)
            if args.json:
                print(_json(hits))
            else:
                _print_search(hits)
        else:
            result = pipeline.answer(" ".join(args.question), clean=args.clean)
            if args.json:
                print(_json(result))
            else:
                _print_answer(result)
    except (RagError, OSError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0
