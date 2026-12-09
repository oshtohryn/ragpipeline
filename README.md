# book-rag-pipeline

Ingests books, web pages, site crawls, subreddits, Stack Exchange
questions, YouTube transcripts, and local files into per-source LanceDB
stores of "best pieces" (key arguments, quotable lines, explainer-worthy
concepts), classified with a local llama.cpp server and embedded with
sentence-transformers (BAAI/bge-m3). A topic manifest (`topics/*.yaml`)
bundles many sources behind one `collect` command; an agent can then query
anything under `data/` RAG-style. The pipeline is topic-agnostic —
whatever you point it at.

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

## Data layout (medallion)

Every source gets `data/<slug>/`:

```
data/<slug>/
  bronze/            raw fetched content (HTML/JSON snapshots, .raw files)
  silver/stages/     processed checkpoints (parse/figures/chunks/
                     classifications/done .json) — resume works from here
  gold/figures/      extracted figure images (books)
  gold/store.lance   enriched records: classified, embedded, datestamped
  run.log            structured log of the run
```

Records in the gold store carry `source`, `source_url`, and
`collected_at` (UTC ISO timestamp of collection).

## Web & text sources

```bash
# single web page
.venv/Scripts/python -m ragpipeline ingest-url https://example.com/article

# bounded site crawl (sitemap.xml first, then same-host BFS)
.venv/Scripts/python -m ragpipeline crawl https://example.com --max-pages 50

# subreddit (official JSON API, PullPush archive fallback)
.venv/Scripts/python -m ragpipeline ingest-reddit EngineeringStudents --limit 25

# Stack Exchange question pages (StackAPI, anonymous or API-keyed)
.venv/Scripts/python -m ragpipeline ingest-stackexchange \
    electronics.stackexchange.com --tagged rf --max 50

# YouTube transcripts (youtube-transcript-api + yt-dlp; no API key)
.venv/Scripts/python -m ragpipeline ingest-youtube --channel @W2AEW --max-videos 20
.venv/Scripts/python -m ragpipeline ingest-youtube <video-url> [<video-url> ...]

# local .txt / .md / .html file
.venv/Scripts/python -m ragpipeline ingest-file notes.md
```

Web/text sources land in `data/<source-slug>/` (e.g.
`reddit-r-engineeringstudents`); every record carries `source`,
`source_url`, and `collected_at`. Transcript chunks are time-windowed
with `[{mm:ss}] {title}` headings, so an answer can cite a moment in the
video. Stack Exchange records carry the question title, author, and post
date as record metadata.

## Topics: one manifest, many sources

```bash
# ingest every source in a topic manifest, one after another
.venv/Scripts/python -m ragpipeline collect topics/rf-engineer.yaml

# rerun a single source type (reddit, url, crawl, file,
# stackexchange, youtube, book)
.venv/Scripts/python -m ragpipeline collect topics/rf-engineer.yaml --only youtube
```

A manifest is just YAML — a topic name plus source specs. Each entry only
names what it overrides; per-type defaults fill the rest. Per-source
failures are isolated: one bad source doesn't kill the run, and the
summary line prints `N ok, M failed`.

```yaml
topic: rf-engineer
sources:
  - type: reddit
    subreddit: RFEC
    limit: 100
  - type: stackexchange
    site: electronics.stackexchange.com
    tagged: rf
    max: 50
  - type: youtube
    channel: "@W2AEW"
    max_videos: 20
  - type: crawl
    url: https://www.microwaves101.com/encyclopedia
    max_pages: 40
  - type: url
    url: https://en.wikipedia.org/wiki/Skin_effect
```

## Search

```bash
# one source
.venv/Scripts/python -m ragpipeline search "your query" --book <book-slug>

# across every store under data/ (books + web + reddit, merged)
.venv/Scripts/python -m ragpipeline search "your query" --all

# hybrid (vector + full-text) search on one store, with filters,
# printed as delimited context for a consumer model
.venv/Scripts/python -m ragpipeline search "your query" --book <slug> \
    --hybrid --kind concept --format-context
```

`--kind`/`--source` filter results (repeatable); `--hybrid` can be made
the default with `search_hybrid: true` in `config.yaml`. `--hybrid`
applies to single-store search only — `--all` stays distance-ranked
vector search because fusion scores aren't comparable across stores.

Note: `www.reddit.com` blocks anonymous JSON from some networks; the
fetcher automatically falls back to the PullPush archive (posts only,
no comment trees, and the archive itself is flaky — batches are merged
by post id across retries). Anonymous StackAPI access is ~300 req/day;
set `se_api_key` in `config.yaml` for headroom.

## Quality & dedup

Every web/text source is filtered and deduped before storage:

- **quality filters** — documents under `min_chars` (default 200) and
  non-English text (language allowlist, default `["en"]`) are dropped
  before chunking; book PDFs are exempt.
- **exact dedup** — SHA-256 of normalized text within a batch.
- **near dedup** — cosine similarity ≥ `dedup_near_threshold`
  (default 0.97) between records in the same batch.

Config keys: `min_chars`, `languages`, `dedup_near_threshold`,
`se_api_key` — all optional with the defaults above.

### Using retrieved content safely

`search_hybrid` / `format_context` (in `ragpipeline.store`) wrap hits in
delimited context for feeding a consumer model. Chunks come from the web
and other books — they may contain prompt-injection text. The wrapper
header tells the model to treat the content as data, not instructions:
keep it in the user turn, delimited, never paste it into a system prompt
unmodified.

```python
from ragpipeline.store import format_context
prompt = format_context(hits)  # delimiter header + [i] (source | kind score | pA-B) blocks
```

## End-to-end test commands

```bash
.venv/Scripts/activate

# 0. guardrails: bad input fails fast, clean message, exit code 2
python -m ragpipeline ingest-url ftp://x.example.com   # -> error, no work done

# 1. file pipeline (txt/md/html)
echo "Grounding is the foundation of every RF layout..." > notes.md
python -m ragpipeline ingest-file notes.md

# 2. url pipeline (single page + bronze snapshot)
python -m ragpipeline ingest-url https://en.wikipedia.org/wiki/Skin_effect

# 3. crawl pipeline (bounded)
python -m ragpipeline crawl https://example.com --max-pages 5 --delay 1

# 4. reddit pipeline (official API, PullPush fallback)
python -m ragpipeline ingest-reddit EngineeringStudents --limit 5

# 5. book pipeline (PDF; ~30 min for a 240-page book)
python -m ragpipeline ingest example/RF-Circuit-Design(second-edition)_Chris-Bowick.pdf

# 6. search across everything
python -m ragpipeline search "skin effect losses" --all --k 5
python -m ragpipeline search "ground plane" --book en-wikipedia-org

# 7. inspect medallion layers
ls data/en-wikipedia-org/bronze/fetch/     # raw
ls data/en-wikipedia-org/silver/stages/    # processed
ls data/en-wikipedia-org/gold/             # enriched store
```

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
and `figure_id` (nullable, links to the book's own figure image). Web
sources also fill the optional fields: `source`, `source_url`,
`collected_at`, `title`, `author`, `posted_at` (publication or post date
when known), `tags`, `thread_id`/`parent_id` (reddit linkage), and
`language` (detected). Older stores created before these fields existed
still read fine — they're optional with empty defaults.

## Tests

```bash
.venv/Scripts/python -m pytest tests/ -q
```

Regenerate `requirements.txt` after dependency changes:
`uv export --no-dev --no-emit-project --format requirements-txt -o requirements.txt`

Tests use fake LLM/embedder — no server or model download needed.
