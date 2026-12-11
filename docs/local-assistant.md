# Local assistant guide

The repository ships a local conversational assistant that answers general chat and Next Lab questions with inline citations. It runs on the laptop's 4 GB RTX 3050 Ti inside the 6.7 GiB WSL memory budget.

## What it uses

- Model: the frozen 51/70 `Qwen3.5-0.8B` champion (`w4-r2b1-tri-hnaw40-attr30-hn70-30-lin`), published publicly at [`satyalyadav/nextlab-qwen3.5-0.8b`](https://huggingface.co/satyalyadav/nextlab-qwen3.5-0.8b) and expected locally under `~/.local/share/nextlab-models/nextlab-qwen35-0.8b-w4-51/`. Download the 8-bit GGUF (`nextlab-qwen35-0.8b-w4-51-Q8_0.gguf`, 775 MB) or the full BF16 weights (`hf/`):

```bash
hf download satyalyadav/nextlab-qwen3.5-0.8b \
  --local-dir ~/.local/share/nextlab-models/nextlab-qwen35-0.8b-w4-51 \
  --include 'nextlab-qwen35-0.8b-w4-51-Q8_0.gguf'
```

- Index: the local Qdrant store in `.rag/` with 11,416 passages across 690 documents (distributed in the private [`satyalyadav/nextlab-corpus`](https://huggingface.co/datasets/satyalyadav/nextlab-corpus) dataset under `v4/`).
- Embeddings: FastEmbed `BAAI/bge-small-en-v1.5`, loaded once per session.
- Reranker: `BAAI/bge-reranker-base`, off by default in the CLI (enabled automatically in the Gradio demo when `llama-server` is active).

Generation runs in one of three modes:

- `auto`: routes each turn to RAG or plain chat with a retrieval gate.
- `rag`: always retrieves Next Lab passages and answers from them.
- `chat`: never retrieves, pure general chat.

RAG answers come in two styles: `natural` (2 to 4 sentences with `[S1]` citations) and `terse` (the compact eval-style answer).

## Option A: GGUF server (recommended)

Both steps use the exported GGUF and keep VRAM low. Weights live on the GPU and the process does not load torch.

Terminal 1:

```bash
scripts/serve-local-gguf.sh
```

The script prints the endpoint and model path, then serves on `http://127.0.0.1:8081/v1`. Validate paths without starting the server with `scripts/serve-local-gguf.sh --check`.

Terminal 2, terminal CLI:

```bash
training/.venv-train/bin/python -m nextlab_rag chat --base-url http://127.0.0.1:8081/v1
```

Or the web UI:

```bash
demo/run.sh
```

`demo/run.sh` probes `http://127.0.0.1:8081/health` and uses the running server automatically when no model override is set.

## Option B: direct Hugging Face

No server process. The model loads through transformers from the local weights, in BF16 on CUDA or FP32 on CPU.

```bash
training/.venv-train/bin/python -m nextlab_rag chat
```

```bash
demo/run.sh
```

Add `--4bit` to the CLI for NF4 loading, the lowest VRAM option. `demo/run.sh` falls back to these weights when no `llama-server` is running.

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
- `NEXTLAB_RERANK=1`: enable the reranker. `NEXTLAB_NO_RERANK=1` wins if both are set.
- `LLAMA_SERVER_BIN`: alternate `llama-server` binary.
- `CTX_SIZE`: server context size, 8192 by default.

## Memory notes

- The Q8_0 GGUF is 775 MB on disk and uses about 1.0 GiB VRAM and 0.4 GiB WSL RAM with an 8k context, leaving room to spare on a 4 GB card.
- Keep `--parallel 1` and the 8k context. Larger context or extra slots raise VRAM use.
- Do not load `BAAI/bge-reranker-v2-m3-int8`. The code never selects it. If reranking is on, `BAAI/bge-reranker-base` runs on CPU when free VRAM is under 1 GiB.
- The reranker is off by default because the assistant answers well without it and it costs RAM and latency.
- The direct HF BF16 path loads torch and the full model (about 1.7 GiB VRAM and 1.7 GiB WSL RAM). Prefer Option A when RAM is tight.
