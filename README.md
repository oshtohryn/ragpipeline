# book-rag-pipeline

Ingests large book PDFs into a searchable LanceDB store of "best pieces"
(key arguments, quotable lines, explainer-worthy concepts, and the book's
own figures), using a local llama.cpp server for classification and
sentence-transformers (BAAI/bge-m3) for embeddings.

## Setup (uv — recommended)

```bash
uv sync --extra dev --native-tls   # creates .venv from uv.lock
```

> `--native-tls` is needed on this machine because the Anaconda
> `SSL_CERT_FILE` env var points at a missing file. If yours is fine,
> plain `uv sync --extra dev` works.

Or with plain pip:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -e . --no-deps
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

## Web & text sources

```bash
# single web page
.venv/Scripts/python -m ragpipeline ingest-url https://example.com/article

# bounded site crawl (sitemap.xml first, then same-host BFS)
.venv/Scripts/python -m ragpipeline crawl https://example.com --max-pages 50

# subreddit (official JSON API, PullPush archive fallback)
.venv/Scripts/python -m ragpipeline ingest-reddit EngineeringStudents --limit 25

# local .txt / .md / .html file
.venv/Scripts/python -m ragpipeline ingest-file notes.md
```

Web/text sources land in `data/<source-slug>/` (e.g.
`reddit-r-engineeringstudents`); every record carries `source`,
`source_url`, and `collected_at`.

## Search

```bash
# one source
.venv/Scripts/python -m ragpipeline search "your query" --book <book-slug>

# across every store under data/ (books + web + reddit, merged)
.venv/Scripts/python -m ragpipeline search "your query" --all
```

Note: `www.reddit.com` blocks anonymous JSON from some networks; the
fetcher automatically falls back to the PullPush archive (posts only,
no comment trees).

## Using the store from another project

The store is a plain folder (`data/<book-slug>/store.lance`) — copy it or
point at it directly:

```python
import lancedb
db = lancedb.connect("data/<book-slug>/store.lance")
table = db.open_table("chunks")  # table name: "chunks"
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

Regenerate `requirements.txt` after dependency changes:
`uv export --no-dev --no-emit-project --format requirements-txt -o requirements.txt`

Tests use fake LLM/embedder — no server or model download needed.