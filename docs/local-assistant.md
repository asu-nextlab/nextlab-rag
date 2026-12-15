# Local assistant guide

The repository ships a local conversational assistant that answers general chat and Next Lab questions with inline citations. It runs on the laptop's 4 GB RTX 3050 Ti inside the 6.7 GiB WSL memory budget.

## What it uses

- Model: the frozen 51/70 `Qwen3.5-0.8B` champion (`w4-r2b1-tri-hnaw40-attr30-hn70-30-lin`), published publicly at [`satyalyadav/nextlab-qwen3.5-0.8b`](https://huggingface.co/satyalyadav/nextlab-qwen3.5-0.8b) and expected locally under `~/.local/share/nextlab-models/nextlab-qwen35-0.8b-w4-51/`. Download the 8-bit GGUF (`nextlab-qwen35-0.8b-w4-51-Q8_0.gguf`, 775 MB) or the full BF16 weights (`hf/`):

```bash
hf download satyalyadav/nextlab-qwen3.5-0.8b \
  --local-dir ~/.local/share/nextlab-models/nextlab-qwen35-0.8b-w4-51 \
  --include 'nextlab-qwen35-0.8b-w4-51-Q8_0.gguf'
```

- Index: `.rag/` holds the active corpus index. The private `v5/` release has the latest corpus (786 documents, 8,215 chunks) and Qdrant index (12,703 passages). [satyalyadav/nextlab-corpus](https://huggingface.co/datasets/satyalyadav/nextlab-corpus)
- Embeddings: FastEmbed `BAAI/bge-small-en-v1.5`, loaded once per session.
- Reranker: `BAAI/bge-reranker-base`, off by default in both the CLI and Gradio demo to keep responses fast and stay well inside the 4 GB VRAM and 6.7 GiB WSL RAM limits (enable with `--rerank`, `NEXTLAB_RERANK=1`, or the UI checkbox; when enabled at demo startup it warms in the background).

Generation runs in one of three modes:

- `auto`: routes each turn to RAG or plain chat with a retrieval gate.
- `rag`: always retrieves Next Lab passages and answers from them.
- `chat`: never retrieves, pure general chat.

RAG answers come in two styles: `natural` (2 to 4 sentences with `[S1]` citations) and `terse` (the compact eval-style answer).

## Option A: GGUF server (recommended)

For the web UI, run `demo/run.sh`. It reuses a healthy local server or starts one when the GGUF and `llama-server` are available. Ctrl-C stops the demo and any server it started. Set `NEXTLAB_NO_AUTO_LLAMA=1` to skip auto-start. The demo warms the in-memory dense and BM25 index and sends a short request to prime the server before opening the UI.

For the terminal CLI, start the server in one terminal.

```bash
scripts/serve-local-gguf.sh
```

The script looks for `LLAMA_SERVER_BIN`, then the newest executable `llama-prism-*` build in `~/3050ti-lab/runtime/`, then `llama-server` on `PATH`. It prints the endpoint and model path, then serves on `http://127.0.0.1:8081/v1` by default. Use `scripts/serve-local-gguf.sh --check` to print and validate the resolved command.

Connect from a second terminal.

```bash
training/.venv-train/bin/python -m nextlab_rag chat --base-url http://127.0.0.1:8081/v1
```

## Option B: direct Hugging Face

No server process. The model loads through transformers from the local weights, in BF16 on CUDA or FP32 on CPU.

```bash
training/.venv-train/bin/python -m nextlab_rag chat
```

```bash
demo/run.sh --model-path ~/.local/share/nextlab-models/nextlab-qwen35-0.8b-w4-51/hf
```

Add `--4bit` to the CLI for NF4 loading to reduce VRAM use. `demo/run.sh` falls back to the local HF weights when it cannot reuse a healthy server and auto-start is disabled or unavailable.

## CLI usage

```bash
training/.venv-train/bin/python -m nextlab_rag chat \
  --mode auto --rag-style natural --top-k 5
```

Useful flags:

- `--base-url URL` and `--model NAME` for an OpenAI-compatible server such as `llama-server`.
- `--model-path DIR` to point at Full-FT weights or a PEFT adapter directory.
- `--4bit` for 4-bit loading of local weights.
- `--thinking` to enable model reasoning output. Off by default.
- `--no-stream` to print each answer at once.
- `--rerank` and `--no-rerank` to toggle the cross-encoder.
- `--once TEXT --json` for a single non-interactive turn with a JSON result.

Slash commands inside the REPL:

- `/mode <auto|rag|chat>`
- `/style <natural|terse>`
- `/rerank <on|off>`
- `/sources` shows sources for the last answer
- `/clear` resets the conversation
- `/help`
- `/quit` or `/exit`

## Environment variables

- `NEXTLAB_RAG_BASE_URL`: OpenAI-compatible base URL, for example `http://127.0.0.1:8081/v1`. Setting it selects the HTTP backend.
- `NEXTLAB_RAG_MODEL`: model name sent to that server. Defaults to `nextlab-qwen35-0.8b-w4-51`.
- `NEXTLAB_MODEL_PATH`: local Hugging Face weights or adapter directory.
- `NEXTLAB_ADAPTER`: LoRA adapter directory, lower priority than `NEXTLAB_MODEL_PATH`.
- `NEXTLAB_GGUF_PATH`: GGUF file the launcher serves.
- `NEXTLAB_LLAMA_PORT`: port for `llama-server` and the `demo/run.sh` health probe. Defaults to 8081.
- `NEXTLAB_NO_AUTO_LLAMA=1` skips starting a local server. The demo can still reuse a healthy server.
- `NEXTLAB_RERANK=1`: enable the reranker. `NEXTLAB_NO_RERANK=1` wins if both are set.
- `LLAMA_SERVER_BIN`: alternate `llama-server` binary.
- `CTX_SIZE`: server context size, 8192 by default.

## Memory and speed

- The 775 MB Q8_0 GGUF runs with all layers on the GPU, one slot, and an 8k context. Larger contexts or extra slots raise VRAM use.
- The server batches prompt processing and caches prompt tokens. The demo keeps the hybrid index in WSL RAM for subsequent RAG turns.
- Do not load `BAAI/bge-reranker-v2-m3-int8`. The code never selects it. If reranking is on, `BAAI/bge-reranker-base` runs on CPU when free VRAM is under 1 GiB.
- Set `NEXTLAB_NO_RERANK=1` to save RAM and skip reranking latency.
- The direct HF BF16 path loads torch and the full model (about 1.7 GiB VRAM and 1.7 GiB WSL RAM). Prefer Option A when RAM is tight.
