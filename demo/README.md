# Next Lab Q&A demo

Ask questions about the indexed corpus and follow citations to the passages used
in each answer. The demo also supports general chat and keeps history for each
conversation.

## Quickstart

Set up the corpus and model using the [repository quickstart](../README.md#quickstart).
The launcher uses `NEXTLAB_DEMO_PYTHON` when set. Otherwise it looks for Python
in `training/.venv-train`, then `.venv`, then on `PATH` as `python3`.
Install the requirements in the environment it will use.

```bash
python -m pip install -r demo/requirements.txt
NEXTLAB_DEMO_PYTHON="$VIRTUAL_ENV/bin/python" demo/run.sh --config configs/demo.toml
```

Open `http://127.0.0.1:7860`. The demo defaults to `dataset/` and `.rag/` and
warms retrieval before starting the UI. The launcher can reuse a healthy
`llama-server` or start one on port 8081. Ctrl-C stops the demo and any server
the launcher started. Set `NEXTLAB_NO_AUTO_LLAMA=1` to skip starting a server.
If no server is available, the demo looks for the local Hugging Face weights.

## Choose a model and index

Use an OpenAI-compatible endpoint or load local Hugging Face weights.

```bash
demo/run.sh --base-url http://127.0.0.1:8081/v1 \
  --model nextlab-qwen35-0.8b-w4-51
demo/run.sh --model-path ~/.local/share/nextlab-models/nextlab-qwen35-0.8b-w4-51/hf
```

To query a different dataset, pass the matching index and the embedder used to
build it. This example uses the hashing index from the [RAG pipeline example](../README.md#rag).

```bash
demo/run.sh --dataset-dir captures/nextlab-example/dataset \
  --rag-dir captures/nextlab-example/index --embedder hashing --retrieval-mode bm25
```

The demo applies defaults first, then the [config file](../configs/demo.toml),
environment variables, and CLI flags.
An endpoint or model path selected at a higher priority replaces a backend choice
from a lower priority. To see the settings before starting the demo, run
`demo/run.sh --config configs/demo.toml --resolve-config`.

## Controls

- `auto` routes each question. `rag` always retrieves passages. `chat` runs general chat.
- `natural` produces a conversational RAG answer. `terse` uses the short evaluation style.
- Retrieval mode switches between hybrid, dense, and BM25 search. The
  `BAAI/bge-reranker-base` reranker is off by default and requires `torch` and
  `transformers` (available in `training/.venv-train` or `pip install -e ".[train]"`).
- Retrieved sources shows the passages and marks cited sources. The question banks
  show presets when the local evaluation files are present.
- **New conversation** clears your chat history.

See the [local assistant guide](../docs/local-assistant.md) for server options
and the terminal chat interface.
