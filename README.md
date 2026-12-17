# Next Lab RAG

Build datasets, run retrieval and chat, fine-tune models, and compare results with
the four Next Lab pipelines and a local Gradio demo.

- The public model includes BF16 weights and a 775 MB Q8_0 GGUF. [satyalyadav/nextlab-qwen3.5-0.8b](https://huggingface.co/satyalyadav/nextlab-qwen3.5-0.8b)
- The private `v5/` corpus has 786 documents, 8,215 chunks, and an index of 12,703 passages. [satyalyadav/nextlab-corpus](https://huggingface.co/datasets/satyalyadav/nextlab-corpus)

## Quickstart

From a fresh checkout, create a Python 3.11 or newer environment. Use an account
with access to the corpus when signing in to Hugging Face.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[rag,dev,demo]" huggingface_hub
hf auth login
hf download satyalyadav/nextlab-corpus --repo-type dataset \
  --local-dir captures/nextlab-v5 --include 'v5/**' --max-workers 1
cp -a captures/nextlab-v5/v5/dataset dataset
mkdir -p .rag eval
cp -a captures/nextlab-v5/v5/embeddings/current.json \
  captures/nextlab-v5/v5/embeddings/indexes .rag/
cp -a captures/nextlab-v5/v5/questions/questions.v3.jsonl eval/
nextlab rag search --config configs/rag.toml 'What is ASUniverse?'
```

The first query may download the embedding model into `.rag/cache/`. If you
already have a dataset and index elsewhere, pass both `--dataset-dir` and
`--rag-dir`. Keep the corpus and index paired.

Download the GGUF and install a compatible `llama-server` for local generation.
The launcher reuses a healthy local server or starts one when it finds the binary
and GGUF. See the server setup and other backends in the [local assistant guide](docs/local-assistant.md).

```bash
hf download satyalyadav/nextlab-qwen3.5-0.8b \
  --local-dir ~/.local/share/nextlab-models/nextlab-qwen35-0.8b-w4-51 \
  --include 'nextlab-qwen35-0.8b-w4-51-Q8_0.gguf'
NEXTLAB_DEMO_PYTHON="$VIRTUAL_ENV/bin/python" demo/run.sh --config configs/demo.toml
```

Open `http://127.0.0.1:7860`. You can also use the existing `.venv-pdf` for CLI
commands or `training/.venv-train` for the demo and local Hugging Face models.
See the [demo guide](demo/README.md) for requirements.

## Four pipelines

### Data

Collect local files or crawl seed URLs, normalize and redact text, then write
versioned document, chunk, and provenance tables. Set the input directory in the
[Data config](configs/data.toml) or pass it on the command line.

```bash
nextlab data run --config configs/data.toml --input-dir raw
nextlab data verify --dataset-dir captures/nextlab-example/dataset
```

To update an existing dataset without rebuilding it from scratch, add, replace,
remove, or re-chunk documents with `nextlab data update`, or edit individual
chunks with `nextlab data chunks`. Add `--dry-run` to preview counts before
writing.

```bash
nextlab data update --dataset-dir captures/nextlab-example/dataset --input-dir new-raw --dry-run
nextlab data update --dataset-dir captures/nextlab-example/dataset --input-dir new-raw
DOC_ID=$(python3 -c 'import json; print(json.loads(open("captures/nextlab-example/dataset/documents.jsonl").readline())["doc_id"])')
nextlab data chunks add --dataset-dir captures/nextlab-example/dataset --doc-id "$DOC_ID" --text "Additional note."
nextlab data verify --dataset-dir captures/nextlab-example/dataset
```

### RAG

Build an index, update an existing index incrementally, search for passages, or
send passages to a model for a cited answer. The [RAG config](configs/rag.toml)
selects the dataset, index, and adapters. After updating a dataset, run
`nextlab rag update` to reuse embeddings for unchanged passages and embed only
new or modified ones.

```bash
nextlab rag index --dataset-dir captures/nextlab-example/dataset \
  --rag-dir captures/nextlab-example/index --embedder hashing
nextlab rag update --dataset-dir captures/nextlab-example/dataset \
  --rag-dir captures/nextlab-example/index --embedder hashing
nextlab rag search --dataset-dir captures/nextlab-example/dataset \
  --rag-dir captures/nextlab-example/index --embedder hashing 'What is Next Lab?'
nextlab rag ask --config configs/rag.toml --base-url http://127.0.0.1:8081/v1 \
  --model nextlab-qwen35-0.8b-w4-51 'What is ASUniverse?'
```

### Training

Prepare supervised fine-tuning splits from retrieval records, check overlap
with evaluation questions, and plan a local run. Point the
[Training config](configs/train.toml) at your splits and evaluation set. Install
`.[train]` for training and add `.[qlora]` for 4-bit QLoRA.

```bash
nextlab train prepare --prepared-path captures/prepared.jsonl \
  --output-dir training/data/nextlab-example
nextlab train check-leakage --config configs/train.toml
nextlab train run --config configs/train.toml --dry-run
```

### Evaluation

Compare retrieval modes on the same questions. To compare generated answers,
add answer arms to the [Evaluation config](configs/eval.toml) and set a baseline,
or supply existing prediction files. The report grades required facts and
citations and gives paired confidence intervals against the baseline.

```bash
nextlab eval retrieval --config configs/eval.toml
nextlab eval compare --config configs/eval.toml \
  --arm-predictions hybrid=eval/hybrid.jsonl --arm-predictions dense=eval/dense.jsonl
```

See the [evaluation guide](docs/evaluation.md) for the benchmark history and
previous results.

## Swapping components

- For Data, set `collector` to `web_crawler` with `seed_urls` or use `local_files`.
  Choose `sliding_window` or `paragraph` for chunking and `regex_pii` or `none`
  for redaction. Review each record's rights and completeness before sharing it.
- For RAG, point `--dataset-dir` and `--rag-dir` to a matching pair. Run
  `nextlab rag update` after editing the dataset to reuse vectors for unchanged
  passages. Changing the embedder or embedding model triggers a full rebuild.
  Choose `hybrid`, `dense`, or `bm25` with `--retrieval-mode`, and `none`,
  `cross_encoder`, or `fastembed` with `--reranker`.
- Point `--base-url` and `--model` at an OpenAI-compatible server such as
  `llama-server`, or pass `--model-path` for local Hugging Face weights or a LoRA
  adapter. Store endpoint credentials in `NEXTLAB_RAG_API_KEY`.
- Set the training `--method` to `lora`, `qlora`, or `full_bf16` and run
  `nextlab train run` on whichever GPU machine or cluster you use.
- In evaluation, add a named retrieval or answer arm for each setting you want
  to compare. Keep the same questions and split across arms.

## Repository layout

The [architecture reference](docs/architecture.md) covers package locations, file
formats, and index validation. New commands run through `nextlab` or
`python -m nextlab`. Existing entry points are still available.

```bash
python -m nextlab_rag --help
python -m nextlab_scraper --help
demo/run.sh --help
scripts/serve-local-gguf.sh --check
```
