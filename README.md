# book-rag-pipeline

Ingests large book PDFs into a searchable LanceDB store of "best pieces"
(key arguments, quotable lines, explainer-worthy concepts, and the book's
own figures), using a local llama.cpp server for classification and
sentence-transformers (BAAI/bge-m3) for embeddings.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
```

Edit `config.yaml`: `llm_url` / `llm_model` (llama-server OpenAI endpoint),
`embed_model`, `data_dir`.

## Ingest a book

```bash
python -m ragpipeline ingest path/to/book.pdf
```

Runs five stages (parse → figures → chunks → classify → store) with
checkpoint files under `data/<book-slug>/stages/`. Kill and re-run at any
time: completed stages are skipped. Logs go to `data/<book-slug>/run.log`;
extracted figures to `data/<book-slug>/figures/`.

## Search

```bash
python -m ragpipeline search "your query" --book <book-slug> --k 8
```

## Using the store from another project

The store is a plain folder (`data/<book-slug>/store.lance`) — copy it or
point at it directly:

```python
import lancedb
db = lancedb.connect("data/<book-slug>/store.lance")
table = db.open_table("records")
```

Or reuse this package's helpers:

```python
from pathlib import Path
from ragpipeline.store import Embedder, search

embedder = Embedder("BAAI/bge-m3")  # loads once, reuse it
hits = search(Path("data/<book-slug>/store.lance"), embedder, "query", k=8)
for h in hits:
    print(h.kind, h.score, h.summary, f"p{h.page_start}-{h.page_end}")
    if h.figure_id:
        print("  figure:", h.figure_id)  # data/<book-slug>/figures/<figure_id>.png
```

Each record has: `text`, `kind` (argument/quote/concept/figure), `score`
(classification confidence), `summary`, `page_start`/`page_end`, `heading`,
and `figure_id` (nullable, links to the book's own figure image).

## Tests

```bash
.venv/Scripts/python -m pytest tests/ -q
```

Tests use fake LLM/embedder — no server or model download needed.