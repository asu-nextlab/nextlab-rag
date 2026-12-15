# NextLab RAG tools

Public code for the Next Lab collector, local RAG prototype, fine-tuning scripts, and local conversational assistant.

- **Fine-tuned model (public on Hugging Face):** [`satyalyadav/nextlab-qwen3.5-0.8b`](https://huggingface.co/satyalyadav/nextlab-qwen3.5-0.8b) (BF16 weights and 775 MB 8-bit `Q8_0` GGUF for local `llama.cpp` inference; `51/70` [72.9%] on the fixed 70-question dev eval vs. `38/70` [54.3%] for base `Qwen3.5-0.8B` + RAG).
- **Reviewed corpus dataset (private on Hugging Face):** [`satyalyadav/nextlab-corpus`](https://huggingface.co/datasets/satyalyadav/nextlab-corpus) (`v5/`, access required; kept private because public access to source pages does not grant blanket reuse rights). Check each record's rights and license fields.

The current export has 786 documents and 8,215 chunks. The current local index
splits those chunks into 12,703 passages of at most 384 tokenizer tokens.

Version 2.0 added a self-contained local release bundle at
`release/nextlab-corpus-v2/` with JSONL tables, a BEIR-style benchmark, and a
dataset card. Version 2.3 (`release/nextlab-corpus-v2.3/`) updated the corpus
to 304 documents and 4,564 chunks, version 4 (`release/nextlab-corpus-v4/`,
uploaded to `v4/` in `satyalyadav/nextlab-corpus`) expanded it to 690 documents,
7,547 chunks, and 11,416 indexed passages (adding 386 new primary sources, 5
revised documents including publisher accessibility text for the three annual
reports, and 9 provenance-only captures, with all 4,564 historical chunks
unchanged), and version 5 (`release/nextlab-corpus-v5/`, uploaded to `v5/` in
`satyalyadav/nextlab-corpus`) expands it to 786 documents, 8,215 chunks, and
12,703 indexed passages (merging Phases 10 through 14 plus Lead Closeout Waves
1 and 2 with 96 new primary and recovered sources, 22 revised documents, and 1
provenance-only capture, while keeping all historical benchmark chunks intact). The v3 eval files are
`eval/questions.v3.jsonl` (70 active dev questions plus 30 comparison-only test
questions), `eval/fresh.v3.jsonl` (24 independent questions), and
`eval/holdout.v4.jsonl` (30 clean candidate holdout questions, 27 answerable
and 3 unanswerable, awaiting human review). Version 3.0 of `eval/manifest.json`
records the v2.3 baseline counts, split status, hashes, and absence rechecks. The
bundles are private because source rights are unresolved. The v2 test split is
not a clean holdout.

## Quickstart

Create an environment, install the pinned packages, and sign in with an account
that can access the private dataset:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-rag.txt -r requirements-dev.txt
hf auth login
hf download satyalyadav/nextlab-corpus --repo-type dataset --local-dir . \
  --include 'v5/**' --max-workers 1
mv v5/dataset ./dataset
mkdir -p .rag && mv v5/embeddings/current.json v5/embeddings/indexes .rag/
python -m nextlab_rag search 'What is ASUniverse?'
```

The private `v5/` bundle includes a roughly 64 MB Qdrant index (`12,703` passages)
matching the redacted `v5/dataset/` corpus hashes. Search uses
it when its corpus, model, schema, and pinned library signatures match. The
first query may download model files into ignored `.rag/cache` and builds a
local in-memory fast-index cache (`fast_index_v1.npz` and `fast_index_v1.json`)
inside the index directory for warm sub-100 ms retrieval.

Search runs a dense query and a BM25 query, fuses the ranked lists, and reranks
the top 50 passages with `BAAI/bge-reranker-v2-m3-int8`. The first reranked
search downloads about 0.6 GB of reranker files. Pass `--no-rerank` to skip the
reranker on a low-memory machine. On the v2.0 dev split, the reranker raised
hit@5 from 82.5% to 93.7%, kept hit@10 at 96.8%, raised MRR from 0.627 to
0.767, and raised multi-hop both-chunk coverage from 41.2% to 58.8%. Those are
historical v2.0 results; the v2.3 corpus and v3 questions have not been rescored
with this configuration.

## Local conversational assistant

Run the fine-tuned [`satyalyadav/nextlab-qwen3.5-0.8b`](https://huggingface.co/satyalyadav/nextlab-qwen3.5-0.8b) model locally for general chat and grounded Next Lab Q&A with inline citations:

```bash
hf download satyalyadav/nextlab-qwen3.5-0.8b \
  --local-dir ~/.local/share/nextlab-models/nextlab-qwen35-0.8b-w4-51 \
  --include 'nextlab-qwen35-0.8b-w4-51-Q8_0.gguf'
scripts/serve-local-gguf.sh
python -m nextlab_rag chat --base-url http://127.0.0.1:8081/v1
```

See [docs/local-assistant.md](docs/local-assistant.md) for GGUF server setup, direct Hugging Face weight loading, slash commands, and memory notes.

## Verify source provenance

This optional check downloads the saved source files and the historical inputs
referenced by the active export. The full source store is about 791 MB.

```bash
hf download satyalyadav/nextlab-corpus --repo-type dataset --local-dir . \
  --include 'dataset/**' --include 'sources/**' \
  --include 'history/path-map.jsonl' --include 'history/collections/**' \
  --include '.rag/current.json' --include '.rag/indexes/**' --max-workers 1
python -m nextlab_scraper.review_export --verify-only --repo-root . --export-dir dataset
```

## Rebuild the index

If search reports stale signatures, build or resume the local CPU index:

```bash
./scripts/index-capped.sh
```

The runner needs user systemd. It limits memory to 2 GB, disables swap, uses
one CPU thread, stops after five minutes without a checkpoint, and has a
90-minute deadline. Systemd stops the service on OOM. To stop an active run:

```bash
systemctl --user stop nextlab-rag-memory-rebuild
```

`ask` needs an explicit chat-completions endpoint and model. Set
`NEXTLAB_RAG_BASE_URL` and `NEXTLAB_RAG_MODEL`; set `NEXTLAB_RAG_API_KEY` when
the endpoint requires bearer authentication. The CLI does not call a default
hosted service.

The default prompt is tuned for Qwen3.5-0.8B: five 1,200-character passages, no
worked examples, question last, and one source label. The CLI cleans the answer to one
short sentence plus one label, keeps the raw answer in JSON output, and refuses
when a question asks for an achieved value but the passages give only a target.
Use `--prompt-style compact` for the multi-label prompt and `--prompt-style json`
for the structured prompt. Use `--no-clean` to keep raw model output.

Run the tests with `python -m pytest -q`. The collector uses Python's standard
library. PDF extraction tries `pdftotext` first and can use optional `pypdf`
as a fallback.

Run retrieval on the dev split with:

```bash
python scripts/eval_retrieval.py --repo-root . --split dev --top-k 10 \
  --candidate-limit 50 --rerank
```

Transcript and OCR text may be sampled or incomplete. Preserve source-specific
completeness notes and rights fields with derived results.

See [evaluation status and next steps](docs/evaluation.md) for the benchmark,
retrieval decisions, and planned model comparison.
