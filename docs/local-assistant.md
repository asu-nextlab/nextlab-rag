# Local assistant guide

The Next Lab assistant answers general questions and searches the local corpus
for cited answers. Run it in the terminal or open the local web demo.

## Model and index

Download the 775 MB Q8_0 GGUF for `llama-server` or the BF16 weights in `hf/`
for direct loading. The public model scored 51 of 70 on the fixed dev benchmark.
[satyalyadav/nextlab-qwen3.5-0.8b](https://huggingface.co/satyalyadav/nextlab-qwen3.5-0.8b)

```bash
hf download satyalyadav/nextlab-qwen3.5-0.8b \
  --local-dir ~/.local/share/nextlab-models/nextlab-qwen35-0.8b-w4-51 \
  --include 'nextlab-qwen35-0.8b-w4-51-Q8_0.gguf'
```

By default, the assistant uses `dataset/` and `.rag/`. The `v5/` corpus has
786 documents and 8,215 chunks. Its Qdrant index holds 12,703 passages
embedded with FastEmbed's `BAAI/bge-small-en-v1.5`. Get the corpus and index
using the [repository quickstart](../README.md#quickstart).

## Run a GGUF model

For the web UI, run either command from the checkout.

```bash
demo/run.sh
demo/run.sh --config configs/demo.toml
```

The launcher reuses a healthy local server or starts one when the GGUF and
`llama-server` are available. Ctrl-C stops the demo and any server it started.
The demo warms the retrieval index and sends a short request to prime the server
before opening the UI.

For terminal chat, start the server in one terminal.

```bash
scripts/serve-local-gguf.sh
```

The script checks `LLAMA_SERVER_BIN`, then the newest executable
`llama-prism-*` build in `~/3050ti-lab/runtime/`, then `PATH`. It serves on
`http://127.0.0.1:8081/v1` by default. Run `scripts/serve-local-gguf.sh --check`
to inspect the command without starting the server.

Connect from a second terminal with either command.

```bash
nextlab rag chat --base-url http://127.0.0.1:8081/v1
training/.venv-train/bin/python -m nextlab_rag chat --base-url http://127.0.0.1:8081/v1
```

## Load Hugging Face weights directly

Transformers loads the model in BF16 on CUDA or FP32 on CPU. Install the
training dependencies to use this path. The launcher can fall back to the
local weights if it cannot find or start a healthy server.

```bash
training/.venv-train/bin/python -m nextlab_rag chat
demo/run.sh --model-path ~/.local/share/nextlab-models/nextlab-qwen35-0.8b-w4-51/hf
```

You can also pass a PEFT adapter directory to `--model-path`. Add `--4bit`
for NF4 loading to reduce VRAM use.

## Chat controls

The assistant defaults to `auto` mode, which checks whether each turn needs
retrieval. Use `rag` to retrieve on every turn or `chat` for general chat.
The `natural` RAG style writes 2 to 4 sentences with citations like `[S1]`.
The `terse` style uses the short evaluation format.

```bash
training/.venv-train/bin/python -m nextlab_rag chat \
  --mode auto --rag-style natural --top-k 5
```

Use `--thinking` to enable model reasoning output, `--no-stream` to print the
whole answer at once, or `--once TEXT --json` for one turn with JSON output.
Use `--rerank` or `--no-rerank` to control the cross-encoder.

In the terminal, `/mode <auto|rag|chat>`, `/style <natural|terse>`, and
`/rerank <on|off>` change settings. Use `/sources` to see the last answer's
sources, `/clear` to reset the conversation, and `/quit` or `/exit` to leave.
Run `/help` to see the commands again.

## Environment variables

| Variable | Effect |
| --- | --- |
| `NEXTLAB_RAG_BASE_URL` | Selects an OpenAI-compatible endpoint |
| `NEXTLAB_RAG_MODEL` | Model alias sent to the endpoint, default `nextlab-qwen35-0.8b-w4-51` |
| `NEXTLAB_RAG_API_KEY` | Bearer token for an endpoint that requires one |
| `NEXTLAB_MODEL_PATH` | Local Hugging Face weights or PEFT adapter |
| `NEXTLAB_ADAPTER` | Adapter path when `NEXTLAB_MODEL_PATH` is unset |
| `NEXTLAB_GGUF_PATH` | GGUF file to serve |
| `NEXTLAB_LLAMA_PORT` | Port for `llama-server` and the demo's health probe, default 8081 |
| `NEXTLAB_NO_AUTO_LLAMA=1` | Skips starting a server and allows reuse of a healthy server |
| `NEXTLAB_RERANK=1` | Enables reranking. `NEXTLAB_NO_RERANK=1` takes priority when both are set |
| `LLAMA_SERVER_BIN` | Path to an alternate `llama-server` binary |
| `CTX_SIZE` | Server context size, default 8192 |

## Memory and speed

- The GGUF settings target a 4 GB RTX 3050 Ti and a 6.7 GiB WSL memory limit.
  They put all layers on the GPU with one slot and an 8,192-token context.
- The server caches prompt tokens. The demo keeps the retrieval index in RAM
  for subsequent turns.
- Chat and the demo default to no reranking. When enabled, the local
  `BAAI/bge-reranker-base` can fall back to CPU when free VRAM is under 1 GiB.
- Direct Hugging Face BF16 loading used about 1.7 GiB of VRAM and 1.7 GiB
  of WSL RAM on the test laptop.
