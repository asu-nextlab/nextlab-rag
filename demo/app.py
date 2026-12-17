#!/usr/bin/env python3
"""Stream chat and cited RAG answers in Gradio."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from nextlab.config import (  # noqa: E402
    ConfigError,
    load_config_file,
    merge_config,
    parse_bool_env,
    read_jsonl,
    redact_secrets,
    resolve_backend_layers,
)
from nextlab.rag.adapters import build_rag_backend  # noqa: E402
from nextlab.rag.interfaces import EMBEDDER_NAMES, RETRIEVAL_MODES, RagConfig  # noqa: E402
from nextlab.rag.pipeline import RagPipeline  # noqa: E402
from nextlab_rag.chat import (  # noqa: E402
    DEFAULT_CHAT_MODEL_NAME,
    DEFAULT_LLAMA_PORT,
    DEFAULT_RERANK_MODEL,
    ChatBackend,
    ChatResponse,
    probe_openai_server,
)
from nextlab_rag.indexing import EMBEDDING_MODEL  # noqa: E402

if TYPE_CHECKING:
    import gradio as gr

CSS = """
html, body { background: #eff0ea !important; }
.gradio-container { background: #eff0ea !important; max-width: 900px !important; margin: 0 auto !important; }
.nl-head { padding: 26px 0 18px; border-bottom: 2px solid #191b17; }
.nl-head h1 { margin: 16px 0 6px; font-family: Georgia, "Times New Roman", serif;
              font-size: 42px; font-weight: 400; line-height: 1; letter-spacing: -0.02em; color: #191b17; }
.nl-head p { margin: 0; color: #666b60; font-size: 14px; }
.nl-head .nl-model { color: #8c1d40; font-weight: 600; }
#nl-chat { border: 1px solid #d1d4c9; background: #f7f7f1 !important; }
#nl-chat .message { font-size: 15px; line-height: 1.55; color: #191b17 !important; }
#nl-chat a { color: #8c1d40 !important; }
.gradio-container input, .gradio-container textarea { background: #fff !important; color: #191b17 !important; }
#nl-chat .message.user { background: #f0e2e6 !important; border: 1px solid #e3cdd5; }
#nl-ask { background: #8c1d40; color: #fff; border: 0; }
#nl-ask:hover { background: #731733; }
#nl-bank-list { max-height: 320px; overflow-y: auto; }
#nl-bank-list table { width: 100%; }
.nl-status { min-height: 20px; margin: 8px 2px 0; color: #666b60; font-size: 12px; }
.nl-status .route { color: #8c1d40; font-weight: 600; }
.nl-sources { margin-top: 4px; border-top: 1px solid #d1d4c9; padding-top: 12px; }
.nl-sources table { width: 100%; border-collapse: collapse; font-size: 12px; color: #3f443b; }
.nl-sources th, .nl-sources td { border-bottom: 1px solid #e1e3da; padding: 6px 6px; text-align: left; vertical-align: top; }
.nl-sources th { font-weight: 600; color: #191b17; }
.nl-sources .rank { white-space: nowrap; color: #8c1d40; font-weight: 600; }
.nl-sources .cite-pill { display: inline-block; margin-left: 4px; padding: 1px 5px; border-radius: 8px;
                         background: #f0e2e6; color: #8c1d40; font-size: 10px; font-weight: 700;
                         text-transform: uppercase; letter-spacing: 0.03em; }
.nl-sources .snippet { color: #5d6258; }
.nl-sources .nl-none { margin: 0; color: #666b60; font-size: 12px; }
"""

HEAD = """
<meta name="color-scheme" content="light">
<script>
  (() => {
    const url = new URL(window.location.href);
    if (url.searchParams.get("__theme") !== "light") {
      url.searchParams.set("__theme", "light");
      window.location.replace(url.toString());
    }
  })();
</script>
"""

GREETING = "Ask about Next Lab or start a general conversation."

MODE_CHOICES: list[tuple[str, str]] = [
    ("Auto", "auto"),
    ("Next Lab RAG", "rag"),
    ("General chat", "chat"),
]
MODE_LABELS = {"auto": "Auto", "rag": "Strict RAG", "chat": "Chat"}
RAG_STYLE_CHOICES: list[tuple[str, str]] = [
    ("Conversational", "natural"),
    ("Terse", "terse"),
]

EXAMPLES = [
    "Hey! What can you help me with?",
    "What is Next Lab at ASU and who leads it?",
    "How do students get involved in it?",
    "What hourly wage do Zoom Fellows receive?",
    "Write a 3-line bash loop to list .jsonl files",
]

BANK_PATHS = {
    "Dev questions (v3)": ("eval/questions.v3.jsonl", "dev"),
    "Fresh evaluation (v3)": ("eval/fresh.v3.jsonl", "fresh"),
}
CITATION = re.compile(r"(?<!`)(\[S[1-9][0-9]*\])(?!`)")


def load_question_banks(root: Path = REPO) -> dict[str, list[str]]:
    banks = {}
    for name, (path, split) in BANK_PATHS.items():
        try:
            rows = read_jsonl(root / path)
        except (OSError, ValueError):
            continue
        questions = [
            row["question"] for row in rows
            if row.get("split") == split and isinstance(row.get("question"), str) and row["question"].strip()
        ]
        if questions:
            banks[name] = questions
    return banks


def status_html(response: ChatResponse, mode: str) -> str:
    route = "Next Lab RAG" if response.route == "rag" else "General chat"
    parts = [
        f'{html.escape(MODE_LABELS.get(mode, mode))} &rarr; '
        f'<span class="route">{html.escape(route)}</span>'
    ]
    if response.route == "rag":
        if response.abstained:
            detail = "no supported answer"
            if response.sources:
                count = len(response.sources)
                detail += f" ({count} source{'s' if count != 1 else ''})"
        elif response.sources:
            count = len(response.sources)
            detail = f"{count} source{'s' if count != 1 else ''}"
            if response.cited_ids:
                detail += ", cited " + ", ".join(html.escape(value) for value in response.cited_ids)
            else:
                detail += ", uncited (check sources below)"
        else:
            detail = "no sources"
        parts.append(f"({detail})")
    parts.append(f"{response.elapsed_seconds:.1f}s")
    parts.append(html.escape(response.backend_name))
    return '<div class="nl-status">' + " &middot; ".join(parts) + "</div>"


def _sources_message(text: str) -> str:
    return (
        '<div class="nl-sources">'
        f'<p class="nl-none">{html.escape(text)}</p></div>'
    )


def sources_panel(response: ChatResponse) -> str:
    if response.route != "rag":
        return _sources_message("No Next Lab sources retrieved for this turn (general chat).")
    if not response.sources:
        return _sources_message("No Next Lab sources retrieved for this turn.")

    cited = {str(value) for value in response.cited_ids}
    rows = []
    for source in response.sources:
        source_id = str(source.get("id") or "")
        title = html.escape(str(source.get("title") or "Untitled source").strip())
        url = str(source.get("canonical_url") or "")
        try:
            web_link = urlsplit(url).scheme in {"http", "https"}
        except ValueError:
            web_link = False
        if web_link:
            title = f'<a href="{html.escape(url)}" target="_blank" rel="noopener noreferrer">{title}</a>'
        score = source.get("rerank_score")
        if score is None:
            score = source.get("score")
        try:
            score_text = f"{float(score):.3f}" if score is not None else ""
        except (TypeError, ValueError):
            score_text = ""
        snippet = html.escape(" ".join(str(source.get("passage_text") or "").split())[:280])
        rank = html.escape(source_id)
        if source_id in cited:
            rank += ' <span class="cite-pill">cited</span>'
        rows.append(
            "<tr>"
            f'<td class="rank">{rank}</td>'
            f"<td>{title}</td>"
            f'<td class="rank">{score_text}</td>'
            f'<td class="snippet">{snippet}</td>'
            "</tr>"
        )
    return (
        '<div class="nl-sources">'
        "<table><thead><tr><th>Rank</th><th>Source</th><th>Score</th><th>Passage</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def header_html(
    backend_label: str,
    *,
    model_label: str,
    retrieval_mode: str,
    rag_dir: Path,
    title: str = "Next Lab Assistant",
) -> str:
    return f"""
    <div class="nl-head">
      <h1>{html.escape(title)}</h1>
      <p><span class="nl-model">{html.escape(model_label)}</span> &middot; {html.escape(backend_label)}
         &middot; {html.escape(retrieval_mode)} retrieval &middot; <code>{html.escape(str(rag_dir))}</code></p>
    </div>
    """


def build_ui(
    pipeline: RagPipeline,
    *,
    backend: ChatBackend,
    config: DemoConfig,
    question_bank_root: Path = REPO,
) -> gr.Blocks:
    import gradio as gr

    backend_label, model_label = describe_backend(backend, config)

    def update_header(retrieval_mode: str) -> str:
        return header_html(
            backend_label,
            model_label=model_label,
            retrieval_mode=retrieval_mode,
            rag_dir=pipeline.rag_dir,
            title=config.title,
        )

    def respond(
        message: str,
        history: list[dict],
        state,
        mode: str,
        rag_style: str,
        retrieval_mode: str,
        rerank: bool,
    ):
        text = (message or "").strip()
        history = list(history or [])
        if not text:
            yield (gr.skip(),) * 5
            return

        history = history + [
            {"role": "user", "content": text},
            {"role": "assistant", "content": ""},
        ]
        yield history, state, "", "", ""

        response: ChatResponse | None = None
        streamed = ""
        try:
            if retrieval_mode not in RETRIEVAL_MODES:
                raise ValueError("Invalid retrieval mode")
            if state is None:
                state = pipeline.create_assistant(mode=mode, rag_style=rag_style, rerank=bool(rerank))
            state.retrieval_mode = retrieval_mode
            for delta, candidate in state.stream_turn(
                text, mode=mode, rag_style=rag_style, rerank=bool(rerank)
            ):
                if delta:
                    streamed += delta
                    history[-1] = {"role": "assistant", "content": streamed}
                    yield history, state, "", "", ""
                if candidate is not None:
                    response = candidate
        except Exception as exc:
            print(f"Demo turn failed: {exc}", file=sys.stderr, flush=True)
            history[-1] = {
                "role": "assistant",
                "content": "The assistant could not answer. Check the demo log for details.",
            }
            yield history, state, "", "", ""
            return

        final_text = response.text if response is not None else streamed
        if response is not None and response.route == "rag":
            final_text = CITATION.sub(r"`\1`", final_text)
        history[-1] = {
            "role": "assistant",
            "content": final_text or "I could not produce an answer for that turn.",
        }
        status = status_html(response, mode) if response is not None else ""
        sources = sources_panel(response) if response is not None else ""
        yield history, state, "", status, sources

    def new_conversation():
        return [{"role": "assistant", "content": GREETING}], None, "", "", ""

    banks = load_question_banks(question_bank_root)

    def show_questions(bank: str, search: str):
        questions = banks.get(bank, [])
        query = (search or "").strip().casefold()
        matches = [question for question in questions if query in question.casefold()]
        status = f"{len(matches)} questions" if questions else "This bank is unavailable."
        return gr.update(samples=[[question] for question in matches]), status

    def choose_question(sample):
        if not sample:
            return gr.skip()
        if isinstance(sample, (list, tuple)):
            return sample[0] if sample else gr.skip()
        return str(sample)

    with gr.Blocks(title=config.title, analytics_enabled=False) as demo:
        header = gr.HTML(update_header(config.retrieval_mode))

        with gr.Row(elem_classes="nl-controls"):
            mode = gr.Radio(
                choices=MODE_CHOICES,
                value="auto",
                label="Mode",
                type="value",
                interactive=True,
            )
            rag_style = gr.Dropdown(
                choices=RAG_STYLE_CHOICES,
                value="natural",
                label="RAG style",
                interactive=True,
            )
            retrieval_mode = gr.Dropdown(
                choices=RETRIEVAL_MODES,
                value=config.retrieval_mode,
                label="Retrieval mode",
                interactive=True,
            )
            rerank = gr.Checkbox(
                label=f"Rerank ({DEFAULT_RERANK_MODEL})",
                value=config.rerank,
                interactive=True,
            )

        retrieval_mode.change(update_header, retrieval_mode, header, queue=False)
        assistant_state = gr.State()

        chatbot = gr.Chatbot(
            value=[{"role": "assistant", "content": GREETING}],
            show_label=False,
            container=False,
            height=480,
            layout="panel",
            buttons=[],
            elem_id="nl-chat",
        )

        status_view = gr.HTML("", elem_id="nl-status")

        with gr.Accordion("Retrieved sources", open=False):
            sources_view = gr.HTML("", elem_id="nl-sources")

        with gr.Row():
            message = gr.Textbox(
                placeholder="Ask about Next Lab, or ask a general question",
                show_label=False,
                container=False,
                scale=8,
                autofocus=True,
            )
            ask = gr.Button("Ask", variant="primary", scale=1, elem_id="nl-ask")

        new_chat = gr.Button("New conversation", size="sm")

        gr.Examples(examples=EXAMPLES, inputs=message, label="Try one", cache_examples=False)

        with gr.Accordion("Question banks", open=False):
            if banks:
                default_bank = next(iter(banks))
                with gr.Row():
                    bank = gr.Dropdown(
                        choices=list(banks), value=default_bank, label="Bank", interactive=True
                    )
                    search = gr.Textbox(label="Search questions", placeholder="Filter questions")
                bank_status = gr.Markdown(f"{len(banks[default_bank])} questions")
                question_list = gr.Dataset(
                    components=["textbox"],
                    samples=[[question] for question in banks[default_bank]],
                    headers=["Select a question to ask it"],
                    layout="table",
                    samples_per_page=112,
                    show_label=False,
                    elem_id="nl-bank-list",
                )
                bank.change(show_questions, [bank, search], [question_list, bank_status], queue=False)
                search.change(show_questions, [bank, search], [question_list, bank_status], queue=False)
                question_list.click(choose_question, question_list, message, queue=False)
            else:
                gr.Markdown("No local question banks found.")

        outputs = [chatbot, assistant_state, message, status_view, sources_view]
        inputs = [message, chatbot, assistant_state, mode, rag_style, retrieval_mode, rerank]
        message.submit(respond, inputs, outputs, concurrency_id="conversation")
        ask.click(respond, inputs, outputs, concurrency_id="conversation")
        new_chat.click(new_conversation, outputs=outputs, concurrency_id="conversation")

    return demo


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
    demo = build_ui(pipeline, backend=backend, config=config)
    demo.queue(default_concurrency_limit=1).launch(
        server_name=config.host,
        server_port=config.port,
        footer_links=[],
        css=CSS,
        head=HEAD,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
