# Next Lab pipeline architecture

`nextlab/` contains the four pipelines and their CLI commands. Each pipeline takes
a typed config and exposes its main operations as Python methods or functions.
`python -m nextlab` and the installed `nextlab` command use the same dispatcher.
The checkout also includes the Gradio app in `demo/`.

## Data

`nextlab.data` collects raw sources, normalizes document text, redacts selected
fields, and writes a versioned dataset. The registries cover source collectors
`local_files` and `web_crawler`, normalizers `default` and `passthrough`,
redactors `none` and `regex_pii`, and chunkers `sliding_window` and `paragraph`.

| File | Contents |
| --- | --- |
| `documents.jsonl` | Document IDs, text, source metadata, and rights fields |
| `chunks.jsonl` | Chunk IDs, parent document IDs, and chunk text |
| `provenance.jsonl` | Source and processing records for each document |
| `review/correction-ledger.jsonl` | Corrections, with an empty file for a dataset that has none |
| `manifest.json` | Dataset version, record counts, redaction counts, file hashes, and redacted config |

`nextlab data verify` checks record IDs, document and chunk relationships,
required metadata, and chunk text. `nextlab data export` wraps the reviewed
export process and takes explicit export and review directories.

`nextlab data update` and `DataPipeline.update()` modify an existing dataset in
place without rebuilding untouched records. Incoming documents match existing
records by `doc_id` or `canonical_url`. Modified documents replace their record
and regenerate their chunks while keeping provenance history and correction
links. The updater skips unchanged documents unless `--force` is set or the
chunking settings changed. The same command removes documents
(`--remove-doc-id`, `--remove-url`) and re-chunks existing documents
(`--rechunk-doc-id`, `--rechunk-all`).

`nextlab data chunks` (`add`, `update`, `upsert`, `remove`, `apply`) and
`DataPipeline.update_chunks()` edit individual chunks directly. Each edit
validates parent document IDs, unique chunk IDs, non-empty text, rights
metadata, and correction ledger references. Both commands accept `--dry-run` to
preview counts without writing to disk. Committed updates stage files, verify
the staged dataset, and replace files atomically under an exclusive directory
lock while leaving untouched legacy fields and `review/` files intact.

## RAG

`nextlab.rag` uses a Data pipeline dataset or a compatible reviewed export.
`nextlab rag index` writes a generation under the index directory and updates its
`current.json` pointer. `nextlab rag update`, `RagPipeline.update_index()`, and
`nextlab_rag.update_index()` sync the index after dataset edits. When the active
generation uses the same embedding model, artifact identity, schema, passage
limits, and package versions, the updater reuses stored dense vectors for
unchanged passages and embeds only new or modified passages. It then verifies
the staged generation and switches `current.json` atomically. When no active
generation exists, settings change, or `--force-rebuild` is set, the updater
falls back to a full rebuild. `search` returns ranked passages. `ask` builds an
answer from those passages. `chat` keeps history and can route each turn to RAG
or general chat.

| Component | Choices |
| --- | --- |
| Embedder | `fastembed` or `hashing` |
| Retrieval | `hybrid` ranks dense and BM25 results together, `dense` uses cosine similarity, and `bm25` ranks by text |
| Reranker | `none`, `cross_encoder`, or `fastembed` |
| Answer prompt | `qwen`, `compact`, `json`, or `natural` |
| Chat backend | `openai` for OpenAI-compatible endpoints or `hf` for local Hugging Face weights |

An index signature binds the generation to the dataset and correction ledger
hashes, embedding model and artifacts, schema, and installed retrieval package
versions. Point search and chat at the dataset used to build the index. Changing
the retrieval mode or reranker can use the same index. Changing the corpus or
embedder requires a matching index.

A valid warm search can read the existing manifest, Qdrant storage, and
`fast_index_v1.npz` and `fast_index_v1.json` under the active generation. The
search code takes a transient advisory lock and validates the current pointer
and manifest. If the fast index cache is missing or stale, it can regenerate
those fast index files from Qdrant.

The demo warms the RAG pipeline once. Each Gradio session gets its own assistant
and history. The assistants use the pipeline's shared embedder and reranker.

## Training

`nextlab.training` assembles supervised fine-tuning splits from prepared
records, checks them against evaluation questions, and runs fine-tuning jobs on
whatever compute environment you choose. The available methods are `lora`,
`qlora`, and `full_bf16`. Export a checkpoint as `hf-merged` or generate
conversion commands with `gguf-plan`. Training outputs and leakage reports live
with their run artifacts.

## Evaluation

`nextlab.evaluation` runs retrieval and answer arms over the same ordered set of
benchmark questions. Retrieval reports include hit rates, recall, rank, and
latency. Answer grading checks required facts and citations. Comparisons keep
every benchmark question in the paired bootstrap, including ones with missing
predictions, and write JSON and Markdown reports.

## Config and older commands

Settings load in order. Defaults come first, then the TOML or JSON file, named
environment variables, and command-line flags. Unknown config keys cause an
error. Run manifests redact fields such as API keys and tokens. Use the
[example configs](../configs/) to see how to select supported components.

`nextlab_rag/` and `nextlab_scraper/` contain the original CLIs and the shared
retrieval, capture, and reviewed export code. Historical evaluation runners and
validators live in `eval/` and `scripts/`. See the
[evaluation guide](evaluation.md) for the benchmark and experiment history.
