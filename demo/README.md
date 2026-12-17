# Next Lab Q&A demo

Ask questions about the indexed corpus and follow inline citations to the passages used in each answer. The demo also supports general chat and keeps history for each browser session.

## Quickstart

Set up the corpus and model using the [repository quickstart](../README.md#quickstart).
The launcher uses `NEXTLAB_DEMO_PYTHON` when set. Otherwise it looks for Python in `training/.venv-train`, then `.venv`, then on `PATH` as `python3`. Install the requirements in the environment it will use.

```bash
python -m pip install -r demo/requirements.txt
NEXTLAB_DEMO_PYTHON="$VIRTUAL_ENV/bin/python" demo/run.sh --config configs/demo.toml
```

Open `http://127.0.0.1:7860`. The demo uses `dataset/` and `.rag/` by default, serves a lightweight local web UI over HTTP and Server-Sent Events, and warms retrieval before accepting requests. The launcher reuses a healthy `llama-server` or starts one on port 8081. Ctrl-C stops the demo and any server the launcher started. Set `NEXTLAB_NO_AUTO_LLAMA=1` to skip starting a server. If no server is available, the demo looks for local Hugging Face weights.

## Architecture

- `demo/app.py` handles CLI flags, layered config resolution, warmup, and server startup.
- `demo/service.py` manages isolated per-session `NextLabAssistant` instances, streaming turns, source serialization, and prompt suggestions.
- `demo/server.py` exposes the static web assets and JSON/SSE API endpoints using Python's standard library HTTP server.
- `demo/web/` contains the single-page chat interface (`index.html`, `styles.css`, `app.js`).

## Choose a model and index

Use an OpenAI-compatible endpoint or load local Hugging Face weights.

```bash
demo/run.sh --base-url http://127.0.0.1:8081/v1 \
  --model nextlab-qwen35-0.8b-w4-51
demo/run.sh --model-path ~/.local/share/nextlab-models/nextlab-qwen35-0.8b-w4-51/hf
```

To query a different dataset, pass the matching index and the embedder used to build it. This example uses the hashing index from the [RAG pipeline example](../README.md#rag).

```bash
demo/run.sh --dataset-dir captures/nextlab-example/dataset \
  --rag-dir captures/nextlab-example/index --embedder hashing --retrieval-mode bm25
```

The demo applies defaults first, then the [config file](../configs/demo.toml), environment variables, and CLI flags. An endpoint or model path selected at a higher priority replaces a backend choice from a lower priority. To see the settings before starting the demo, run `demo/run.sh --config configs/demo.toml --resolve-config`.

## Controls

- Use the mode selector in the composer to switch between `Auto`, `Next Lab RAG`, and `General chat`.
- Open the settings popover in the top bar to adjust mode, answer style (`Conversational` or `Terse`), retrieval mode (`Hybrid`, `Dense`, or `BM25`), and optional reranking (`BAAI/bge-reranker-base`, off by default).
- On the start screen, click a starter prompt or switch to `Eval questions` (with `Shuffle`) when local evaluation files are present.
- Click inline citations (`S1`, `S2`) or the sources disclosure under a reply to inspect passages for that turn.
- Click **New chat** to clear your current conversation.

See the [local assistant guide](../docs/local-assistant.md) for server options and the terminal chat interface.
