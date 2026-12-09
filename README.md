# ragpipeline

**A local RAG ingestion pipeline + vector knowledge base.** Point it at
books (PDF), web pages, site crawls, subreddits, Stack Exchange
questions, YouTube transcripts, or local files — it fetches, filters,
chunks, classifies, embeds, and stores everything into per-source
LanceDB stores. A topic manifest (`topics/*.yaml`) bundles many sources
behind one `collect` command. An agent (or the bundled `ragstore` SDK)
then queries anything under `data/` RAG-style.

The pipeline is **topic-agnostic** — whatever you point it at. "RF
Engineer" is just the first test topic that ships with it.

Everything runs locally: the classify/summarize stage uses any
OpenAI-compatible LLM server (llama.cpp's `llama-server.exe`, Ollama,
LM Studio), embeddings use sentence-transformers (`BAAI/bge-m3`), and
the database is a folder of LanceDB stores — no server to host, no
cloud, no API keys (except an optional free Stack Exchange key).

---

## Contents

- [Architecture at a glance](#architecture-at-a-glance)
- [How this vector DB works (build your own)](#how-this-vector-db-works)
- [Setup](#setup)
- [Configuration](#configuration)
- [Running a local LLM server](#running-a-local-llm-server)
- [Data layout (medallion)](#data-layout-medallion)
- [Ingest commands](#ingest-commands)
- [Topics: one manifest, many sources](#topics-one-manifest-many-sources)
- [Search](#search)
- [Record schema](#record-schema)
- [Quality & dedup](#quality--dedup)
- [Using the store from another project (`ragstore` SDK)](#using-the-store-from-another-project)
- [Retrieval evals](#retrieval-evals)
- [Tests & repo hygiene](#tests--repo-hygiene)
- [Repository layout](#repository-layout)
- [Known limitations & roadmap](#known-limitations--roadmap)

---

## Architecture at a glance

```
                        ┌──────────────── INGEST (per source) ────────────────┐
                        │                                                      │
  book PDF ─────────┐   │   fetch          quality          chunk             │
  web URL ──────────┤   │  ┌────────┐    ┌──────────┐   ┌──────────┐          │
  site crawl ───────┤   │  │bronze  │    │min_chars │   │para/     │          │
  subreddit ────────┼──▶│  │snapshot│──▶ │language  │──▶│window    │          │
  stackexchange ────┤   │  └────────┘    │(lingua)  │   │+ overlap │          │
  youtube ──────────┤   │                └──────────┘   └────┬─────┘          │
  local file ───────┘   │   exact SHA-256 dedup                    │          │
                        │   near dedup (cosine ≥ 0.97)             ▼          │
                        │                                    classify ──────┐ │
                        │                                    (llama-server: │ │
                        │                                    kind/score/    │ │
                        │                                    summary)       │ │
                        │                                            │      │ │
                        │                                            ▼      │ │
                        │                              embed (bge-m3, 1024d) │
                        │                                            │      │ │
                        │                                            ▼      │ │
                        │              gold/store.lance  ◀── 20 cols + vector│
                        └──────────────────────────────────────────────────────┘

                        ┌──────────────── QUERY ────────────────┐
  "your question" ────▶ │ embed query → top-k nearest records  │
                        │ (vector / hybrid RRF, per store)     │
                        │ → delimited context → your agent/LLM │
                        └───────────────────────────────────────┘
```

Five stages, checkpointed (books): `parse → figures → chunks → classify
→ store`. Web sources skip parse/figures — their fetchers already
produced text. Every stage writes a checkpoint file under
`data/<slug>/silver/stages/`, so **kill and re-run at any time** and
completed stages are skipped.

## How this vector DB works

If you've never built a RAG store, this is the whole recipe — every
step below is implemented in this repo:

1. **Chunk the text.** A model can't retrieve or cite a 300-page book.
   Split it into passages of a target size (~900 tokens here) with
   a little overlap so sentences straddling a boundary survive in two
   chunks. Each chunk remembers its page range and heading.
2. **Embed each chunk.** An embedding model (`BAAI/bge-m3`) maps text
   to a fixed-length vector (1024 floats here). Semantically similar
   texts land close together. Vectors are L2-normalized, so cosine
   similarity reduces to a dot product.
3. **Store vectors + metadata in a columnar database.** LanceDB is an
   embedded vector DB: a plain folder on disk, no server. Each record
   is the chunk text, its metadata (kind, source, URL, author, date…),
   and its vector — all in one Arrow table.
4. **Search: embed the query, find neighbors.** The query goes through
   the *same* embedder; LanceDB returns the k records whose vectors are
   closest (smallest cosine distance). That's semantic search — "why
   does skin effect matter at 5 GHz" matches a chunk about *skin depth
   in conductors* without sharing any keywords.
5. **Feed the hits to a model.** Render the top-k records as delimited
   context (`format_context`) and paste it into an LLM prompt with the
   user's question. The model answers from your data and can cite
   sources — that's RAG.

Design choices worth stealing:

- **Per-source stores, not one giant DB.** Each source gets
  `data/<slug>/gold/store.lance`. Re-ingesting one source replaces
  exactly that store; corrupt stores are skipped individually. `search
  --all` merges across stores by true vector distance.
- **Classify on ingest, not at query time.** A local LLM labels every
  chunk `argument | quote | concept | figure` with a confidence score
  and writes a one-line summary. Search results then arrive pre-ranked
  and filterable (`--kind concept`), and summaries give the consumer
  model (and human) a reason to read each hit.
- **Dedup and quality-filter before storing.** Exact dedup by SHA-256
  of normalized text; near dedup by embedding cosine ≥ 0.97; language
  and length filters drop boilerplate. Garbage in the store is garbage
  retrieved later.
- **Store the provenance.** `source`, `source_url`, `collected_at`,
  `title`, `author`, `posted_at`, `tags` — every hit is citable.
- **Injection hygiene.** Retrieved web text may contain prompt
  injection. `format_context` wraps hits in a delimited block with a
  "treat as data" header; keep it in the user turn, never the system
  prompt.

## Setup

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

Then copy `config.example.yaml` → `config.yaml`, point it at your LLM
server and data directory, and start ingesting.

## Configuration

One YAML file (`config.example.yaml` documents every key inline). The
required four:

| Key | Meaning |
|---|---|
| `llm_url` | OpenAI-compatible chat endpoint **including `/v1`** (llama-server, Ollama, LM Studio, vLLM…) |
| `llm_model` | Model name the endpoint serves (any string for llama-server; `ollama list` name for Ollama) |
| `embed_model` | sentence-transformers embedding model (`BAAI/bge-m3`, 1024-dim, normalized) |
| `data_dir` | Where per-source stores live (`./data`) |

Optional (defaults):

| Key | Default | Meaning |
|---|---|---|
| `search_hybrid` | `false` | default search mode (`--hybrid` flag overrides) |
| `min_chars` | `200` | drop documents shorter than this (web/text only) |
| `languages` | `["en"]` | language allowlist (lingua detection) |
| `dedup_near_threshold` | `0.97` | near-duplicate cosine cutoff within a batch |
| `se_api_key` | `""` | Stack Exchange key (anonymous ≈ 300 req/day) |
| `embed_url` | `""` | remote embeddings endpoint — set it to skip torch entirely |
| `embed_dim` | `1024` | vector width for a *remote* embedder (e.g. 768 for nomic-embed-text) |
| `rerank_model` | `""` | cross-encoder for search reranking (e.g. `BAAI/bge-reranker-base`) |

```yaml
llm_url: http://127.0.0.1:9931/v1
llm_model: Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
embed_model: BAAI/bge-m3
data_dir: ./data
```

## Running a local LLM server

The classify stage only needs `/v1/chat/completions`. With llama.cpp:

```powershell
# Windows
llama-server.exe -m models\Qwen4-35B-A3B-Q4_K_M.gguf `
    --host 127.0.0.1 --port 9931 --ctx-size 131072 -ngl 99
```

```bash
# Linux/macOS
llama-server -m models/qwen4-35b-a3b-q4_k_m.gguf \
    --host 127.0.0.1 --port 9931 --ctx-size 131072 --n-gpu-layers 99
```

Sanity check, then point `llm_url` at it:

```bash
curl http://127.0.0.1:9931/v1/chat/completions -d "{\"model\":\"x\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}"
```

- `-ngl 99` offloads all layers to GPU; `-c` sets context size
  (classification prompts are short — 4–8K is enough; big contexts are
  for other workloads sharing the server).
- Ollama: `ollama serve` → `llm_url: http://127.0.0.1:11434/v1`.
- LM Studio: Developer tab → Start Server → `…/v1` on port 1234.

The embedding model needs no server — sentence-transformers downloads
it from the HF hub on first use and caches it (~2 GB for bge-m3).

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

Slugs are derived from the source: books from the filename, URLs from
the host (`en-wikipedia-org`), subreddits as `reddit-r-<name>`, Stack
Exchange as `se-<site>-<tag>`, YouTube channels as `yt-<handle>`.

## Ingest commands

```bash
# a book PDF (5 stages, ~30 min for a 240-page book on one GPU)
python -m ragpipeline ingest path/to/book.pdf

# a single web page
python -m ragpipeline ingest-url https://example.com/article

# bounded site crawl (sitemap.xml first, then same-host BFS)
python -m ragpipeline crawl https://example.com --max-pages 50 --delay 1.5

# a subreddit (official JSON API, PullPush archive fallback)
python -m ragpipeline ingest-reddit EngineeringStudents --limit 25 --sort top

# Stack Exchange questions + answers by site and tag
python -m ragpipeline ingest-stackexchange electronics.stackexchange.com \
    --tagged rf --max 50 --min-score 1 --min-answer-score 0

# YouTube channel or video URLs (transcripts, no API key)
python -m ragpipeline ingest-youtube --channel @W2AEW --max-videos 20
python -m ragpipeline ingest-youtube https://youtu.be/xxxx https://youtu.be/yyyy

# a local .txt / .md / .html file (exempt from web quality filters)
python -m ragpipeline ingest-file notes.md
```

Notes from the field:

- **Reddit**: `www.reddit.com`/`old.reddit.com` block anonymous JSON
  from many networks → automatic PullPush fallback (posts only, no
  comment trees, and the archive is flaky — batches are merged by post
  id across retries and each attempt uses a fresh connection).
- **Stack Exchange**: throttling arrives as HTTP 200 with a
  `throttle_violation` error body; the fetcher backs off (65s ×
  attempt) and retries. Set `se_api_key` for big pulls.
- **YouTube**: videos without transcripts are skipped with a warning;
  transcript chunks are time-windowed with `[{mm:ss}] {title}`
  headings so answers can cite a moment in the video.

## Topics: one manifest, many sources

```bash
python -m ragpipeline collect topics/rf-engineer.yaml
python -m ragpipeline collect topics/rf-engineer.yaml --only youtube
```

A manifest is YAML — a topic name plus source specs. Each entry names
only what it overrides; per-type defaults fill the rest (reddit:
limit 25/top; crawl: 50 pages/1.5s; stackexchange: max 50; youtube:
10 videos). Per-source failures are isolated — one bad source doesn't
kill the run, the summary prints `N ok, M failed`, and the command
exits 1 if anything failed. `topics/rf-engineer.yaml` is a full worked
example (15 sources: two subreddits, three Stack Exchange tags, five
curated URLs, an encyclopedia crawl, two YouTube channels).

```yaml
topic: my-topic
sources:
  - type: reddit
    subreddit: RFEC
    limit: 100
  - type: stackexchange
    site: electronics.stackexchange.com
    tagged: rf
    max: 50
  - type: youtube
    urls: ["@W2AEW", "@BHamilton"]   # channel handles or video URLs
    max_videos: 20
  - type: crawl
    url: https://www.microwaves101.com/encyclopedia
    max_pages: 40
  - type: url
    url: https://en.wikipedia.org/wiki/Skin_effect
  - type: file
    path: notes.md
```

Valid `type`s: `reddit`, `url`, `crawl`, `file`, `stackexchange`,
`youtube`, `book`. `ragpipeline/topics.py` knows these types, never
subjects — a new topic is a new YAML file, zero code.

## Search

```bash
# one source
python -m ragpipeline search "your query" --book <slug>

# across every store under data/ (merged by true vector distance)
python -m ragpipeline search "your query" --all --k 5

# hybrid (vector + full-text, RRF-fused), filtered, LLM-ready output
python -m ragpipeline search "your query" --book <slug> \
    --hybrid --kind concept --format-context
```

- `--kind` / `--source` filter (repeatable); whitelisted columns:
  `kind`, `source`, `book`, `heading`, `author`.
- `--hybrid` is single-store only — fusion scores aren't comparable
  across stores, so `--all` stays distance-ranked vector search.
- Set `rerank_model` in the config to cross-encoder reranking: search
  fetches a 3× candidate pool, then reorders by true (query, chunk)
  relevance before trimming to `--k`. Works for `--all` and
  `--format-context` too.
- Output per hit: kind + classification score, page range, source,
  collection time, then `title — author — posted_at` when present,
  the summary, and the URL.
- `--format-context` wraps everything in a delimited
  "treat as data" block for feeding a consumer model (injection
  hygiene — keep it in the user turn):

```python
from ragpipeline.store import format_context
prompt = format_context(hits)  # delimiter header + [i] (source | kind score | pA-B) blocks
```

## Record schema

The gold store's `chunks` table (20 metadata columns + vector):

| Column | Notes |
|---|---|
| `chunk_id` | `<book>-cNNNNN`, primary identity |
| `book`, `text`, `kind`, `score`, `summary` | slug, passage, `argument/quote/concept/figure`, classification confidence, one-line summary |
| `page_start`, `page_end` | pages (books) or transcript minute-window (YouTube) |
| `heading` | section heading or `[mm:ss] title` for transcripts |
| `figure_id` | nullable — links to `data/<slug>/figures/<id>.png` |
| `source`, `source_url`, `collected_at` | provenance of every hit |
| `title`, `author`, `posted_at`, `tags` | rich attribution (page title, post author, ISO date, flair/SE tags) |
| `thread_id`, `parent_id` | reddit linkage |
| `language` | detected language |
| `vector` | 1024-dim bge-m3, L2-normalized |

Rich fields are optional with empty defaults — stores created before
they existed still read fine, no migration, no forced re-ingest.

## Quality & dedup

Every web/text source is filtered and deduped before storage:

- **quality filters** — documents under `min_chars` (default 200) and
  non-English text (allowlist `languages`, default `["en"]`) are
  dropped before chunking; book PDFs and `ingest-file` are exempt.
- **exact dedup** — SHA-256 of normalized text within a batch.
- **near dedup** — cosine similarity ≥ `dedup_near_threshold`
  (default 0.97) between records in the same batch.

## Using the store from another project

A store is a plain folder. The bundled **`ragstore`** package
(`ragstore/`) is a light, read-only SDK for consumer projects: no
torch, no Prefect, no LangChain — just lancedb + pyarrow + httpx.

```python
from ragstore import open_store, HttpEmbedder

s = open_store("en-wikipedia-org")            # slug under ./data
emb = HttpEmbedder("http://127.0.0.1:11434/v1", "bge-m3")  # any embed endpoint

hits = s.search("skin effect", embedder=emb, k=5, filters={"kind": "concept"})
ctx = s.context("skin effect", max_chars=4000)   # LLM-ready, injection-wrapped
```

Search ladder: no embedder → lexical FTS; embedder + FTS index →
hybrid (RRF); embedder without index → vector. Optional LangChain
retriever: `s.as_retriever(embedder=emb, k=5)`.

```bash
# CLI
pip install -e ragstore
python -m ragstore search "skin effect" --book en-wikipedia-org --k 3
python -m ragstore figures --book rf-circuit-design-second-edition-chris-bowick
python -m ragstore ask "what is skin effect?" --book en-wikipedia-org
```

Env vars: `RAGSTORE_DATA_DIR`, `RAGSTORE_EMBED_URL`,
`RAGSTORE_EMBED_MODEL`, `RAGSTORE_LLM_URL`, `RAGSTORE_LLM_MODEL`
(`ask` defaults to llama-server at `http://127.0.0.1:9931/v1`).

Raw lancedb also works, of course:

```python
import lancedb
db = lancedb.connect("data/<slug>/gold/store.lance")
table = db.open_table("chunks")
```

## Retrieval evals

`evals/<slug>.jsonl` holds seeded questions — one
`{"q": ..., "relevant": [chunk_id, ...], "note": ...}` per line. The
harness scores hit@1 / hit@k / MRR against a store and exits 1 below
the threshold:

```bash
python scripts/eval_retrieval.py en-wikipedia-org --k 8 --fail-under 0.5
```

Stale chunk_ids (after a re-ingest) score as misses with a warning —
never a crash. Three eval files ship with the repo.

## Tests & repo hygiene

```bash
.venv/Scripts/python -m pytest tests/ -q    # 172 tests, no network/LLM needed
```

Tests use fake HTTP transports and fake embedders throughout — the
suite runs in ~60s with no server and no model download.

- **pre-commit hook** (`hooks/install.sh`) runs `scripts/secret_scan.py`
  — blocks commits leaking secrets or personal paths.
- Regenerate `requirements.txt` after dependency changes:
  `uv export --no-dev --no-emit-project --format requirements-txt -o requirements.txt`.

## Repository layout

```
ragpipeline/            the ingestion package
  __main__.py           CLI (ingest, ingest-url, crawl, ingest-reddit,
                        ingest-stackexchange, ingest-youtube,
                        ingest-file, collect, search)
  config.py             YAML config loader
  flow.py               Prefect flows: run_ingest (books) + run_source (web)
  models.py             Document / Chunk / Classification / Record / VideoMeta
  quality.py            language + length filters, content hash
  store.py              LanceDB schema, dedup, search, format_context, Embedder
  topics.py             topic manifests → per-source CLI args
  fetchers/             reddit, stackexchange, youtube, url, sitemap
  stages/               parse, figures, chunk (paragraph + transcript
                        windowing), classify
ragstore/               read-only consumer SDK (separate package)
topics/                 topic manifests (rf-engineer.yaml)
evals/ + scripts/       retrieval eval harness + secret scan
tests/                  172 tests
docs/superpowers/       design doc + implementation plan
```

## Known limitations & roadmap

Observed or deliberate — not bugs, but the next upgrades:

- **Vector dimension is fixed at 1024** (bge-m3) at table creation;
  switching embedding models requires re-ingest. (`embed_dim` covers
  remote embedders; a per-store dimension check is still open.)
- **No cross-store dedup** — the same article crawled twice lands in
  two stores.
- **FTS indexes aren't built automatically** — hybrid search needs one
  per store (legacy stores fall back to vector); `ragstore` can build
  them, or `store_records` could always create one.
- **Reddit rich fields are sparse** — PullPush provides score/flair
  the documents don't all surface yet.
- **Per-source knobs (delays, limits) are CLI/manifest-level**, not
  config-level.
- **Single GPU slot** — llama-server and the embedding model contend;
  ingest and search don't run concurrently well on one card.