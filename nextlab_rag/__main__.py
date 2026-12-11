from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .answering import ask
from .chat import (
    DEFAULT_LLAMA_PORT,
    VALID_MODES,
    VALID_RAG_STYLES,
    ChatResponse,
    NextLabAssistant,
    build_backend,
    probe_openai_server,
)
from .errors import RagError
from .indexing import EMBEDDING_MODEL, index_corpus, search_corpus


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


def _print_search(hits: list[dict[str, Any]]) -> None:
    if not hits:
        print("No retrieved passages.")
        return
    for number, hit in enumerate(hits, 1):
        document = hit["document"]
        chunk = hit["chunk"]
        print(f"[S{number}] {document.get('title', chunk.get('title', 'Untitled source'))}")
        print(f"  {document.get('canonical_url', chunk.get('canonical_url', ''))}")
        print(f"  chunk={hit['chunk_id']} section={chunk.get('section_heading') or '(none)'}")
        print(f"  rights={chunk.get('rights_status', document.get('rights_status'))}; "
              f"license={chunk.get('license_status', document.get('license_status'))}")
        for key in (
            "capture_completeness",
            "completeness_note",
            "source_link_summary",
            "reconciliation_metadata",
        ):
            value = document.get(key)
            if value:
                print(f"  {key}={json.dumps(value, ensure_ascii=False)}")
        for key in ("review_uncertainties", "review_correction_ids", "review_corrections"):
            value = hit.get(key)
            if value:
                print(f"  {key}={json.dumps(value, ensure_ascii=False)}")
        print(f"  {hit['passage_text']}")


def _print_answer(result: dict[str, Any]) -> None:
    print(result["answer"])
    for source in result["sources"]:
        print(f"\n[{source['id']}] {source['title']}")
        print(f"  {source.get('canonical_url') or ''}")
        print(f"  chunk={source.get('chunk_id')} section={source.get('section_heading') or '(none)'}")
        print(f"  rights={source.get('rights_status')}; license={source.get('license_status')}")
        for key in (
            "capture_completeness",
            "completeness_note",
            "source_link_summary",
            "reconciliation_metadata",
            "review_uncertainties",
            "review_correction_ids",
            "review_corrections",
        ):
            value = source.get(key)
            if value:
                print(f"  {key}={json.dumps(value, ensure_ascii=False)}")
        print(f"  {source['passage_text']}")
    if result.get("citation_validation", {}).get("valid") is False:
        print("\nCitation check failed. The answer was replaced with an abstention.", file=sys.stderr)
    print("\nCitation check is structural; it does not prove semantic support.")


_ENV_TRUE_VALUES = {"1", "true", "yes", "on", "enable", "enabled"}
_ENV_FALSE_VALUES = {"0", "false", "no", "off", "disable", "disabled"}

_CHAT_HELP = """\
Commands:
  /mode auto|rag|chat   switch routing (auto, forced RAG, or forced chat)
  /style natural|terse  switch the RAG answer style
  /rerank on|off        toggle the local cross-encoder reranker
  /sources              show the sources behind the last grounded answer
  /clear                forget the conversation history
  /help                 show this help
  /quit or /exit        leave the chat
"""


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _ENV_TRUE_VALUES


def _resolve_rerank_flag(args: argparse.Namespace) -> bool:
    """Resolve the reranker default from explicit flags and the environment."""
    explicit = getattr(args, "rerank", None)
    if explicit is not None:
        return bool(explicit)
    if _env_flag("NEXTLAB_NO_RERANK"):
        return False
    return _env_flag("NEXTLAB_RERANK")


def _print_chat_sources(
    sources: list[dict[str, Any]],
    cited_ids: list[str] | None = None,
) -> None:
    if not sources:
        print("No sources were retrieved for this turn.")
        return
    cited = {str(value) for value in (cited_ids or [])}
    print("Retrieved sources:")
    for source in sources:
        source_id = str(source.get("id") or "")
        marker = " (cited)" if source_id and source_id in cited else ""
        title = source.get("title") or "Untitled source"
        print(f"[{source_id}] {title}{marker}")
        url = source.get("canonical_url")
        if url:
            print(f"  {url}")
        section = source.get("section_heading") or "(none)"
        print(f"  chunk={source.get('chunk_id')} section={section}")
        passage = " ".join(str(source.get("passage_text") or "").split())
        if passage:
            print(f"  {passage}")


def _handle_slash_command(line: str, assistant: NextLabAssistant) -> bool:
    """Run one REPL slash command; return ``True`` when the chat should exit."""
    command, _, argument = line.strip().partition(" ")
    command = command.lower()
    argument = argument.strip()
    if command in {"/quit", "/exit"}:
        return True
    if command == "/help":
        print(_CHAT_HELP, end="")
        return False
    if command == "/mode":
        value = argument.lower()
        if value in VALID_MODES:
            assistant.set_mode(value)
            print(f"Mode set to {assistant.mode}.")
        else:
            print(f"Unknown mode {argument!r}; choose from {', '.join(VALID_MODES)}.")
        return False
    if command == "/style":
        value = argument.lower()
        if value in VALID_RAG_STYLES:
            assistant.set_rag_style(value)
            print(f"RAG style set to {assistant.rag_style}.")
        else:
            print(f"Unknown style {argument!r}; choose from {', '.join(VALID_RAG_STYLES)}.")
        return False
    if command == "/rerank":
        value = argument.lower()
        if value in _ENV_TRUE_VALUES:
            assistant.set_rerank(True)
            print("Reranker enabled.")
        elif value in _ENV_FALSE_VALUES:
            assistant.set_rerank(False)
            print("Reranker disabled.")
        else:
            print("Usage: /rerank on|off")
        return False
    if command == "/sources":
        response = getattr(assistant, "last_response", None)
        if response is None:
            print("No answer yet; ask a question first.")
        elif not response.sources:
            print("The last answer used no retrieved sources.")
        else:
            _print_chat_sources(response.sources, response.cited_ids)
        return False
    if command == "/clear":
        assistant.clear()
        print("Conversation cleared.")
        return False
    print(f"Unknown command {command!r}. Type /help for the command list.")
    return False


def _format_chat_footer(response: ChatResponse) -> str:
    label = "RAG" if response.route == "rag" else "Chat"
    pieces = [label]
    if response.route == "rag":
        if response.cited_ids:
            pieces.append(", ".join(response.cited_ids))
        elif response.abstained:
            pieces.append("no answer")
    pieces.append(f"{response.elapsed_seconds:.1f}s")
    footer = "[" + " · ".join(pieces)
    if response.route == "rag" and response.sources:
        footer += " — type /sources to inspect"
    return footer + "]"


def _run_chat_turn(
    assistant: NextLabAssistant,
    text: str,
    *,
    stream: bool = True,
    as_json: bool = False,
) -> ChatResponse:
    """Run one chat turn, printing the answer, and return the response."""
    if as_json:
        response = assistant.ask_turn(text)
        print(
            _json(
                {
                    "text": response.text,
                    "route": response.route,
                    "reason": response.reason,
                    "abstained": response.abstained,
                    "cited_ids": list(response.cited_ids),
                    "retrieval_query": response.retrieval_query,
                    "elapsed_seconds": response.elapsed_seconds,
                    "backend_name": response.backend_name,
                    "sources": response.sources,
                    "citation_validation": response.citation_validation,
                }
            )
        )
        return response

    if not stream:
        response = assistant.ask_turn(text)
        print(response.text)
        print(_format_chat_footer(response))
        return response

    streamed: list[str] = []
    response: ChatResponse | None = None
    for delta, candidate in assistant.stream_turn(text):
        if candidate is not None:
            response = candidate
            continue
        if not delta:
            continue
        streamed.append(delta)
        sys.stdout.write(delta)
        sys.stdout.flush()
    if response is None:
        raise RagError("chat turn produced no response")
    if streamed:
        sys.stdout.write("\n")
        sys.stdout.flush()
    streamed_text = "".join(streamed)
    if " ".join(streamed_text.split()) != " ".join(response.text.split()):
        print(response.text)
    print(_format_chat_footer(response))
    return response


def _build_chat_assistant(args: argparse.Namespace) -> NextLabAssistant:
    base_url = (
        getattr(args, "base_url", None) or os.environ.get("NEXTLAB_RAG_BASE_URL") or ""
    ).strip() or None
    model_path = (getattr(args, "model_path", None) or "").strip() or None
    env_model_path = (
        os.environ.get("NEXTLAB_MODEL_PATH") or os.environ.get("NEXTLAB_ADAPTER") or ""
    ).strip()
    if base_url is None and model_path is None and not env_model_path:
        port = (os.environ.get("NEXTLAB_LLAMA_PORT") or "").strip() or str(DEFAULT_LLAMA_PORT)
        probe_url = f"http://127.0.0.1:{port}"
        if probe_openai_server(probe_url):
            base_url = probe_url + "/v1"
    repo_root = Path(getattr(args, "repo_root", Path.cwd()))
    backend = build_backend(
        base_url=base_url,
        model=getattr(args, "model", None),
        model_path=model_path,
        repo_root=repo_root,
        load_in_4bit=bool(getattr(args, "load_in_4bit", False)),
        enable_thinking=bool(getattr(args, "thinking", False)),
    )
    return NextLabAssistant(
        repo_root,
        backend,
        rag_dir=getattr(args, "rag_dir", None),
        embedding_model=getattr(args, "embedding_model", EMBEDDING_MODEL),
        mode=getattr(args, "mode", "auto") or "auto",
        rag_style=getattr(args, "rag_style", "natural") or "natural",
        top_k=int(getattr(args, "top_k", 5)),
        rerank=_resolve_rerank_flag(args),
    )


def _run_chat_cli(
    args: argparse.Namespace,
    *,
    assistant: NextLabAssistant | None = None,
) -> int:
    as_json = bool(getattr(args, "json", False))
    once = getattr(args, "once", None)
    if as_json and once is None:
        print("error: --json requires --once", file=sys.stderr)
        return 2
    if assistant is None:
        assistant = _build_chat_assistant(args)
    stream = not bool(getattr(args, "no_stream", False))

    if once is not None:
        try:
            _run_chat_turn(assistant, str(once), stream=stream, as_json=as_json)
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        return 0

    rerank = "on" if getattr(assistant, "rerank", False) else "off"
    print(
        f"Next Lab chat (mode={assistant.mode}, style={assistant.rag_style}, rerank={rerank}). "
        "Type /help for commands."
    )
    while True:
        try:
            line = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            if _handle_slash_command(line, assistant):
                return 0
            continue
        try:
            _run_chat_turn(assistant, line, stream=stream)
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        except (RagError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m nextlab_rag")
    commands = parser.add_subparsers(dest="command", required=True)
    index_parser = commands.add_parser("index", help="build or resume the local Qdrant index")
    search_parser = commands.add_parser("search", help="retrieve hybrid search excerpts")
    ask_parser = commands.add_parser("ask", help="answer from retrieved excerpts using a configured endpoint")
    chat_parser = commands.add_parser("chat", help="chat with the local Next Lab assistant")
    for command in (index_parser, search_parser, ask_parser, chat_parser):
        command.add_argument("--repo-root", type=Path, default=Path.cwd())
        command.add_argument("--rag-dir", type=Path)
        command.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    index_parser.add_argument("--batch-size", type=int, default=32)
    for command in (search_parser, ask_parser):
        command.add_argument("question", nargs="+", help="natural-language question")
        command.add_argument("--json", action="store_true", help="write structured JSON")
    search_parser.add_argument("--top-k", type=int, default=5)
    ask_parser.add_argument("--top-k", type=int, default=10)
    for command in (search_parser, ask_parser):
        command.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder reranker")
    ask_parser.add_argument("--prompt-style", choices=("qwen", "compact", "json"), default="qwen")
    ask_parser.add_argument("--no-clean", action="store_true", help="keep the model's raw answer")
    ask_parser.add_argument("--base-url", help="chat-completions API base URL, or NEXTLAB_RAG_BASE_URL")
    ask_parser.add_argument("--model", help="chat model ID, or NEXTLAB_RAG_MODEL")
    chat_parser.add_argument("--mode", choices=VALID_MODES, default="auto", help="routing mode (default: auto)")
    chat_parser.add_argument(
        "--rag-style", choices=VALID_RAG_STYLES, default="natural", help="RAG answer style (default: natural)"
    )
    chat_parser.add_argument("--top-k", type=int, default=5, help="retrieved passages per RAG turn (default: 5)")
    chat_parser.add_argument(
        "--rerank",
        dest="rerank",
        action="store_true",
        default=None,
        help="enable the local cross-encoder reranker, or NEXTLAB_RERANK=1",
    )
    chat_parser.add_argument(
        "--no-rerank",
        dest="rerank",
        action="store_false",
        help="disable the cross-encoder reranker",
    )
    chat_parser.add_argument("--base-url", help="OpenAI-compatible server base URL, or NEXTLAB_RAG_BASE_URL")
    chat_parser.add_argument("--model", help="model ID for the OpenAI endpoint, or NEXTLAB_RAG_MODEL")
    chat_parser.add_argument(
        "--model-path", help="local HF full-FT or LoRA path, or NEXTLAB_MODEL_PATH / NEXTLAB_ADAPTER"
    )
    chat_parser.add_argument(
        "--4bit",
        dest="load_in_4bit",
        action="store_true",
        help="load the local HF backend in 4-bit NF4",
    )
    chat_parser.add_argument(
        "--thinking", action="store_true", help="enable Qwen thinking mode (default: off)"
    )
    chat_parser.add_argument("--no-stream", action="store_true", help="disable live token streaming")
    chat_parser.add_argument("--once", metavar="TEXT", help="run one non-interactive turn and exit")
    chat_parser.add_argument(
        "--json", action="store_true", help="print structured JSON for --once mode"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    question = " ".join(getattr(args, "question", []))
    try:
        if args.command == "index":
            manifest = index_corpus(
                args.repo_root,
                rag_dir=args.rag_dir,
                model_name=args.embedding_model,
                batch_size=args.batch_size,
            )
            print(_json(manifest))
            return 0
        if args.command == "chat":
            return _run_chat_cli(args)
        if args.command == "search":
            hits = search_corpus(
                question,
                args.repo_root,
                rag_dir=args.rag_dir,
                model_name=args.embedding_model,
                limit=args.top_k,
                rerank=not args.no_rerank,
            )
            if args.json:
                print(_json(hits))
            else:
                _print_search(hits)
            return 0
        result = ask(
            question,
            args.repo_root,
            rag_dir=args.rag_dir,
            model_name=args.embedding_model,
            limit=args.top_k,
            rerank=not args.no_rerank,
            chat_base_url=args.base_url,
            chat_model=args.model,
            prompt_style=args.prompt_style,
            clean=not args.no_clean,
        )
        if args.json:
            print(_json(result))
        else:
            _print_answer(result)
        return 0
    except (RagError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
