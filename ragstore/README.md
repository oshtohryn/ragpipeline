# ragstore

Light, **read-only** SDK for the LanceDB stores produced by `ragpipeline`
(books, web pages, sitemaps ingested into `data/<slug>/`).

Core dependencies: **lancedb, pyarrow, httpx** — no torch, no
sentence-transformers, no Prefect, no LangChain. Semantic search is opt-in
via any OpenAI-compatible embeddings endpoint or your own callable.

## Install

```bash
# from a consumer project (editable / path install)
pip install -e /path/to/ragpipeline-repo/ragstore
# or with uv
uv add ragstore --editable /path/to/ragpipeline-repo/ragstore
```

## Python API

```python
from ragstore import open_store, HttpEmbedder

s = open_store("en-wikipedia-org")                    # slug under ./data
# or: open_store("rf-book", data_dir="/path/to/ragpipeline-repo/data")
# or: open_store("/path/to/ragpipeline-repo/data/wiki/gold/store.lance")

# lexical search — zero ML deps, works out of the box (FTS index)
hits = s.search("skin effect", k=5)

# semantic/hybrid search — pass any embedder
emb = HttpEmbedder("http://127.0.0.1:11434/v1", "bge-m3")   # Ollama
hits = s.search("skin effect", embedder=emb, filters={"kind": "concept"})
# or inject your own: embedder = MyEmbedder()  with .embed(texts) -> vectors

s.records(kind="quote", limit=20)     # plain table reads
s.figures()                           # figure images + captions (when present)
ctx = s.context("skin effect", max_chars=4000)   # LLM-ready context with
                                                 # injection-hygiene header
```

Search ladder: no embedder → lexical FTS; embedder + FTS index → hybrid
(RRF); embedder without index → vector. A store with neither index raises
`StoreError`. Filter columns are whitelisted: `kind`, `source`, `book`,
`heading`.

### LangChain (optional)

```bash
pip install "ragstore[langchain]"
```

```python
r = s.as_retriever(embedder=emb, k=5)   # langchain_core BaseRetriever
docs = r.invoke("skin effect")          # Document(page_content, metadata)
```

## CLI

```bash
python -m ragstore search "skin effect" --book en-wikipedia-org --k 3
python -m ragstore search "skin effect" --book slug --kind concept --json
python -m ragstore figures --book rf-circuit-design-second-edition-chris-bowick
python -m ragstore ask "what is skin effect?" --book en-wikipedia-org
```

`ask` retrieves context and answers via a local OpenAI-compatible chat
endpoint (default: llama-server at `http://127.0.0.1:9931/v1`), printing
the answer plus cited sources.

### Environment variables

| Variable | Purpose | Default |
|---|---|---|
| `RAGSTORE_DATA_DIR` | where slugs resolve | `./data` |
| `RAGSTORE_EMBED_URL` | embeddings endpoint (enables semantic search) | off (lexical) |
| `RAGSTORE_EMBED_MODEL` | embeddings model name | `bge-m3` |
| `RAGSTORE_LLM_URL` | chat endpoint for `ask` | `http://127.0.0.1:9931/v1` |
| `RAGSTORE_LLM_MODEL` | chat model name | Qwen4 GGUF id |

### Setting up an embedding endpoint (optional)

```bash
ollama pull bge-m3
export RAGSTORE_EMBED_URL=http://127.0.0.1:11434/v1
```

Any service implementing `POST /v1/embeddings` works (llama-server with a
bge-m3 GGUF, etc.). The store's vectors are 1024-dim bge-m3; a mismatched
model raises `EmbeddingDimensionError` instead of returning garbage.

## Errors

All errors subclass `RagStoreError`: `StoreError` (missing/unsearchable
store), `EmbeddingDimensionError`, `EmbedError`. The CLI exits 2 with a
message on stderr.