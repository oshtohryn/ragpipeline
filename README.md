# ragpipeline

<p align="center">
  <img src="docs/architecture-flow.gif" alt="ragpipeline data flow: sources → parse → quality gate → chunk → classify → embed → gold LanceDB store → hybrid search / ask, with the Process UI watching live" width="900">
  <br>
  <sub>Animated overview — the full system. <a href="docs/architecture-diagram.html">Open the interactive version</a> (pan, zoom, route tracing).</sub>
</p>

**A local RAG ingestion pipeline + vector knowledge base.** Point it at
books (PDF), web pages, site crawls, Stack Exchange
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

```mermaid
flowchart TB
    classDef bronze fill:#7c2d12,stroke:#fb923c,color:#ffedd5
    classDef silver fill:#334155,stroke:#94a3b8,color:#f1f5f9
    classDef gold   fill:#713f12,stroke:#facc15,color:#fef9c3
    classDef llm    fill:#134e4a,stroke:#2dd4bf,color:#ccfbf1
    classDef ui     fill:#4c1d95,stroke:#a78bfa,color:#ede9fe
    classDef gate   fill:#1e293b,stroke:#64748b,color:#e2e8f0

    subgraph SRC["① sources — anything with text"]
        direction LR
        b["📕 book PDF<br/>ingest --book X"]:::bronze
        w["🌐 URL / sitemap<br/>ingest-url · crawl"]:::bronze
        s["💬 Stack Exchange<br/>ingest-stackexchange"]:::bronze
        v["🎬 YouTube / video<br/>ingest-youtube · ingest-video"]:::bronze
    end

    subgraph ING["② pipeline — Prefect tasks, checkpointed, kill & re-run safe"]
        direction TB
        P["parse<br/>PyMuPDF blocks · trafilatura · yt-dlp"]:::bronze
        G{"quality gate<br/>min_chars · lingua · SHA-256 dedup"}:::gate
        C["chunk<br/>paragraphs + small-to-big windows<br/>child -sNNN carries parent_text"]:::silver
        K["classify & summarize<br/>argument | quote | concept | figure<br/>batched — 1 LLM call per N passages"]:::silver
        V2["verify — video only<br/>drop ungrounded lines · fixes_count++"]:::silver
        E["embed<br/>bge-m3 (or remote HTTP) · batched"]:::silver
        L[("🧠 LLM<br/>llama-server / Ollama")]:::llm
    end

    subgraph GOLD["③ medallion gold store — data/<slug>/gold/"]
        S[("chunks.lance · figures.lance<br/>22 metadata cols + vector + FTS index<br/>re-ingest merges on chunk_id; a replaced PDF replaces the store")]:::gold
    end

    subgraph QRY["④ query — the search ladder"]
        direction LR
        H["hybrid RRF top-k<br/>(vector-only fallback)"]:::gold
        R["cross-encoder rerank<br/>--rerank (opt)"]:::gold
        X["small-to-big expand<br/>--expand N (opt)"]:::gold
        CTX["format_context<br/>injection-hygiene blocks"]:::gold
    end

    A["🔎 search / ask<br/>python -m ragpipeline search …"]:::ui
    UI["🖥️ Process UI — python -m ragpipeline ui<br/>live stages · SSE · trigger runs from browser"]:::ui

    b & w & s --> P
    v --> P
    v -. speech-to-text .-> G
    P --> G --> C --> K --> E --> S
    K -.-> L
    V2 -.-> L
    C -. video .-> V2 -.-> E
    S --> H --> R --> X --> CTX --> A
    UI -. "SSE /api/events · POST /api/trigger" .-> ING
```

Colors follow the medallion: **orange** = raw intake, **slate** =
curated stages, **gold** = what you query. The interactive, dual-theme
version — pan, zoom and stage-by-stage trace animation included — lives
in [docs/architecture-diagram.html](docs/architecture-diagram.html).

Five stages, checkpointed (books): `parse → figures → chunks → classify
→ store`. Web sources skip parse/figures — their fetchers already
produced text. Every stage writes a checkpoint file under
`data/<slug>/silver/stages/`, so **kill and re-run at any time** and
completed stages are skipped. Checkpoints are self-validating: fingerprint
files (`docsfp` / `chunksfp` / `sourcefp`) record what each stage consumed,
so a changed input — new pages in a re-crawl, a replaced PDF — invalidates
downstream stages instead of silently resuming stale ones.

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
  `data/<slug>/gold/store.lance`. Re-ingesting one source touches
  exactly that store — rows merge by `chunk_id` (the new batch wins on
  overlap, records the fetch didn't return survive), so a flaky fetch
  can't shrink a store; corrupt stores are skipped individually. A book
  PDF *replaced* at the same path is the exception: its stages and store
  are discarded wholesale (stale rows of the old content would otherwise
  linger). `search --all` merges across stores by true vector distance.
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
uv sync --extra dev        # creates .venv from uv.lock
```

> Run uv commands **without conda activated**. Conda's activation sets
> `SSL_CERT_FILE` to `$CONDA_PREFIX/ssl/cacert.pem`, but conda keeps the
> bundle under `Library/ssl/`, so uv warns "Invalid SSL_CERT_FILE".
> (`--native-tls` is deprecated; use `--system-certs` if you need it.)

Every command below runs through the project venv — prefix with
`uv run` (or call `.venv/Scripts/python` directly). Bare `python` under a
conda prompt is conda's interpreter and lacks the project deps:

```bash
uv run python -m ragpipeline ui --port 8400
```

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
| `search_hybrid` | `true` | default search mode — measured MRR win on every store; set `false` for vector-only |
| `min_chars` | `200` | drop documents shorter than this (web/text only) |
| `languages` | `["en"]` | language allowlist (lingua detection) |
| `dedup_near_threshold` | `0.97` | near-duplicate cosine cutoff within a batch |
| `se_api_key` | `""` | Stack Exchange key (anonymous ≈ 300 req/day) |
| `embed_url` | `""` | remote embeddings endpoint — set it to skip torch entirely |
| `embed_dim` | `1024` | vector width for a *remote* embedder (e.g. 768 for nomic-embed-text) |
| `rerank_model` | `""` | cross-encoder for search reranking (e.g. `BAAI/bge-reranker-base`) |
| `whisper_model` | `"large-v3"` | faster-whisper model for video speech-to-text; weights download on first use |
| `embed_batch_size` | `32` | texts per embedding request — the OOM guard on big ingests |
| `classify_batch_size` | `8` | passages per classification prompt (fewer round-trips) |
| `expand_context` | `0` | small-to-big neighbours around each hit; `--expand N` overrides per run |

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
                     classifications/done .json) + input fingerprints
                     (docsfp/chunksfp/sourcefp .json) — resume works from
                     here and re-runs stages whose input changed
  gold/figures/      extracted figure images (books)
  gold/store.lance   enriched records: classified, embedded, datestamped
  run.log            structured log of the run
```

Slugs are derived from the source: books from the filename, URLs from
host **and** path (`en-wikipedia-org-wiki-skin-effect` — host-only would
collide when several articles share one host), Stack Exchange as
`se-<site>-<tag>`, YouTube as `yt-<handle-or-video-id>`, local videos as
`vid-<name>`.

## Ingest commands

```bash
# a book PDF (5 stages, ~30 min for a 240-page book on one GPU)
python -m ragpipeline ingest path/to/book.pdf

# a single web page
python -m ragpipeline ingest-url https://example.com/article

# bounded site crawl (sitemap.xml first, then same-host BFS)
python -m ragpipeline crawl https://example.com --max-pages 50 --delay 1.5

# Stack Exchange questions + answers by site and tag
python -m ragpipeline ingest-stackexchange \
    --site electronics.stackexchange.com --tagged rf \
    --max 50 --min-score 1 --min-answer-score 0

# YouTube channel or video URLs (transcripts, no API key)
python -m ragpipeline ingest-youtube --channel @W2AEW --max-videos 20
python -m ragpipeline ingest-youtube https://youtu.be/xxxx https://youtu.be/yyyy

# …or speech-to-text instead of captions: audio → faster-whisper, then an
# LLM proofread pass (--stt). Use when captions are missing, wrong, or in a
# language with no track (uk proven end-to-end).
python -m ragpipeline ingest-youtube https://youtu.be/xxxx --stt

# local video folder or file (speech-to-text + proofread verify pass)
python -m ragpipeline ingest-video --path ~/videos/talks --whisper-model medium

# a local .txt / .md / .html file (exempt from web quality filters).
# Anything else fails fast with exit 2 — a PDF is `ingest`, not this.
python -m ragpipeline ingest-file notes.md

# process-visibility UI: live DAG, logs, analytics, run trigger
python -m ragpipeline ui --port 8400
```

Notes from the field:

- **Stack Exchange**: throttling arrives as HTTP 200 with a
  `throttle_violation` error body; the fetcher backs off (65s ×
  attempt) and retries. Set `se_api_key` for big pulls.
- **YouTube**: videos without transcripts are skipped with a warning;
  transcript chunks are time-windowed with `[{mm:ss}] {title}`
  headings so answers can cite a moment in the video. `--stt` is the
  fallback when captions lie: audio goes through faster-whisper
  (`whisper_model`, default `large-v3`; ~27 s per 18 s clip on CPU int8,
  use `small`/`medium` under RAM pressure) and the transcript then gets
  the same LLM proofread pass as `ingest-video`.

## Process UI

`python -m ragpipeline ui [--port 8400]` serves one vanilla-JS page over a
FastAPI server:

- **Live DAG** — 13 nodes mirroring `server.py`'s GRAPH: `start` carries
  the run's params, `fetch` branches on what the source needs (audio/video
  → speech-to-text → proofread verify; PDF book → parse → figures; web /
  captions / files → straight to the quality gate), and the chain ends
  `… → embed → store → ai → finish`. Off-path branches stay dimmed, a
  stage lights only its next edge, and the verify re-proof cycle is a
  labelled self-loop ("re-proof while fixes remain"). A legend under the
  graph spells out each chain. Checkpoint-skipped stages report
  `cached=true` instead of looking idle, so "what is left" is always
  honest.
- **Progress widget** — per-stage `% · elapsed · eta`; done rows print the
  server-stamped real duration (`done · 35s`) plus metrics (chars, fixes,
  hits, LLM calls + tokens/s, embedding vectors/s), so a tab that reloads
  mid-run never reports `0s` or `NaNs`.
- **Log pane** — pipeline and prefect log records mirrored over SSE,
  including runs triggered from the browser (child processes stream their
  stdout back as bus events).
- **Trigger form** — start any fetch command from the browser; every
  parameter picker carries its own explanation. Runs execute in a child
  process so models are reclaimed on exit and an OOM kills only the run.
- **LanceDB explorer** — medallion frame (bronze / silver / gold layers),
  sample records per store, and collapsible panels with the *original*
  fetched text (`/api/store/{slug}/raw`) — pre-chunk, and for video
  sources pre-verify.
- **Entity graph** — an on-demand button in the store frame sends the
  top-scoring chunks to the local LLM (`/api/entities/{slug}`, cached per
  store); entities render as mention-count pills, co-occurrence within a
  chunk becomes a link, and clicking one lists the chunks it appears in
  with their sources. llama-server down degrades to an error note.
- **Source quality** — per-source trust heuristic (`/api/quality`): 55%
  mean classification score, 25% share of non-thin chunks, 20%
  transcription reliability (fixes per record). Components are returned
  with the score and shown on hover, so a low trust is explainable.
- **Ask panel** — query → hybrid search → formatted context, then one LLM
  call answering in both languages (uk + en); the answer blocks render
  under the box. The `finish` node breathes while the LLM call is in
  flight and completes when the answer reaches the screen.

Events stream over Server-Sent Events with `Last-Event-ID` resume, so a
reloaded tab replays the ring buffer instead of missing the run.

## Topics: one manifest, many sources

```bash
python -m ragpipeline collect topics/rf-engineer.yaml
python -m ragpipeline collect topics/rf-engineer.yaml --only youtube
```

A manifest is YAML — a topic name plus source specs. Each entry names
only what it overrides; per-type defaults fill the rest
(crawl: 50 pages/1.5s; stackexchange: max 50/1s delay; youtube:
10 videos). Per-source failures are isolated — one
bad source doesn't kill the run, the summary prints `N ok, M failed`,
and the command exits 1 if anything failed. `topics/rf-engineer.yaml`
is a full worked example (13 sources: three Stack Exchange tags,
eight curated URLs, an encyclopedia crawl, two YouTube channels).

```yaml
topic: my-topic
sources:
  - type: url
    url: https://example.com/post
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

Valid `type`s: `url`, `crawl`, `file`, `stackexchange`, `youtube`,
`video`, `book`. `ragpipeline/topics.py` knows these types, never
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
- `--expand N` (small-to-big retrieval) surrounds each hit with its N
  neighbouring chunks from the same source, so the consumer model reads
  continuity instead of isolated fragments. Ranks don't change — only
  what the model sees around them.
- Hits also carry their small-to-big parent: ~300-token children are
  what gets indexed (embeddings + full-text), while `--format-context`
  and `Store.context` render the hit's ~1500-token parent (`parent_text`)
  when present — retrieval matches on focused text, the model reads the
  bigger context around it.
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

The gold store's `chunks` table (22 metadata columns + vector):

| Column | Notes |
|---|---|
| `chunk_id` | `<book>-cNNNNN-sNNN` (small-to-big child), primary identity |
| `book`, `text`, `kind`, `score`, `summary` | slug, passage, `argument/quote/concept/figure/filler`, classification confidence, one-line summary |
| `page_start`, `page_end` | pages (books) or transcript minute-window (YouTube) |
| `heading` | section heading path or `[mm:ss] title` for transcripts |
| `figure_id` | nullable — links to `data/<slug>/gold/figures/<id>.png` |
| `source`, `source_url`, `collected_at` | provenance of every hit |
| `title`, `author`, `posted_at`, `tags` | rich attribution (page title, post author, ISO date, flair/SE tags) |
| `thread_id` | SE question thread a record belongs to |
| `parent_id`, `parent_text` | small-to-big: the ~1500-token parent this child was grouped under |
| `fixes_count` | proofread fixes applied by the verify pass (video/STT sources) |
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
never a crash.

The companion **answer-quality** harness scores what the consumer model
actually says, over the same question files: retrieve → answer from context
only → an LLM judge rates `faithful` (claims grounded in context) and
`relevant` (answers the question), gating on mean faithfulness:

```bash
python scripts/eval_answer.py en-wikipedia-org --k 8 --fail-under 0.5
```

This one needs a live LLM server (it *is* the answer under test); a dead
server or an unparseable judge scores that question 0 instead of crashing
the run. Two eval files ship with the repo, and
`tests/test_eval.py` runs the whole harness (metrics, stale-reference
handling, `main()` report + exit code) against a fake-embedder store on
every pytest run, so a regression in `search_hybrid` or the harness
fails CI without needing a model or a corpus.

## Measurements

Everything below was measured on one machine against a local
llama-server (Qwen4-35B-A3B Q4_K_M) and a local bge-m3 embedder — no
cloud, no API keys. Reproduce with `scripts/eval_retrieval.py` and
`scripts/bench_classify.py`.

### Retrieval: which rung of the ladder earns its keep

12 seeded questions over two stores (5 Wikipedia articles, 7 book
chapters). Each row is one strategy applied to both
stores; `--mode vector|hybrid`, `--rerank`, `--expand N`.

| Store (n) | vector hit@1 / MRR | hybrid hit@1 / MRR | + rerank hit@1 / MRR | + expand |
|---|---|---|---|---|
| en-wikipedia-org (5) | 0.333 / 0.468 | 0.333 / **0.533** | **0.500** / **0.576** | ranks unchanged, 42k-char context |
| rf-circuit-design…chris-bowick (7) | 0.625 / 0.750 | **0.750** / **0.812** | 0.750 / 0.781 | ranks unchanged, 160k-char context |

Mean MRR across stores: vector **0.479** → hybrid **0.542** → rerank
0.625. Hybrid leads on both stores and costs nothing per query (the
FTS index is built at ingest). Rerank buys hit@1 where vectors mis-rank
(Wikipedia: 0.333 → 0.500) but loses a little elsewhere — with n = 3–7
questions that difference is noise, so it stays opt-in. Expand never
changes ranks (it wraps hits *after* ranking); it buys the consumer
model continuity at the price of prompt size.

### Classify throughput: batching and workers compound

24 real book chunks through the live llama-server, four strategies:

| Strategy | Wall time | LLM calls | Speedup vs A |
|---|---|---|---|
| A — serial, one passage per call | 1455.7 s | 24 | 1.0× |
| B — workers=4, one passage per call | 644.7 s | 24 | 2.3× |
| C — serial, 8 passages per prompt | 276.6 s | 3 | 5.3× |
| D — workers=4, 8 passages per prompt | **134.7 s** | 3 | **10.8×** |

The bench also caught a real bug: batch replies were truncated by the
default `max_tokens=300`, so every batch silently fell back to
per-chunk calls (pre-fix C measured 450.8 s / 27 calls). Batch prompts
now request headroom (`96 × passages + 128` tokens).

### Choosing a retrieval strategy

<table>
  <thead>
    <tr><th>Rung</th><th>What it changes</th><th>Measured effect</th><th>Cost</th><th>Verdict</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><b>1 · vector-only</b></td>
      <td>cosine-distance top-k</td>
      <td>mean MRR 0.479 — baseline</td>
      <td>—</td>
      <td>Fallback when a store has no FTS index yet</td>
    </tr>
    <tr>
      <td><b>2 · hybrid (+FTS, RRF)</b></td>
      <td>fuses keyword and semantic rankings</td>
      <td>mean MRR 0.542 — wins on both stores</td>
      <td>FTS index at ingest; ~0 s per query</td>
      <td><b>Default.</b> Free win, measured everywhere</td>
    </tr>
    <tr>
      <td><b>3 · + rerank</b></td>
      <td>cross-encoder reorders a 3× pool</td>
      <td>hit@1 0.333→0.500 on Wikipedia; MRR −0.02 elsewhere (noise at n=3–7)</td>
      <td>+0.2–1.3 s/query + model load</td>
      <td>Opt-in (<code>rerank_model</code>) for hard questions</td>
    </tr>
    <tr>
      <td><b>4 · + expand</b></td>
      <td>small-to-big: neighbours around each hit</td>
      <td>ranks unchanged by design; context grows to 42–160k chars</td>
      <td>prompt size per query</td>
      <td>Per-query flag (<code>--expand N</code>) when the consumer model must read continuity</td>
    </tr>
  </tbody>
</table>

Why these defaults and not fancier ones: hybrid's win is measured on
every store and costs nothing per query, so it ships on. Rerank's win
is real but store-specific at this sample size, so it ships off until a
corpus proves it. Expand changes what the model reads, not what ranks,
so it is a per-query decision. MMR and HyDE were researched and
deferred: MRR/diversity trades recall for variety on single-source
stores where recall is already 0.875–1.0 at k=8.

## Tests & repo hygiene

```bash
.venv/Scripts/python -m pytest -q           # 313 tests, no network/LLM needed
```

Tests use fake HTTP transports and fake embedders throughout — the
suite runs in ~75s with no server and no model download. One bare
`pytest` invocation collects both suites (`tests/` pipeline +
`ragstore/tests/` SDK); CI repeats it on py3.12 and py3.13.

- **pre-commit hook** (`hooks/install.sh`) runs `scripts/secret_scan.py`
  — blocks commits leaking secrets or personal paths; CI repeats it.
- **Lint**: `uvx ruff check .` (ruleset pinned in `pyproject.toml`
  `[tool.ruff.lint]`; broad `except` guards are deliberate and documented
  per site). CI runs it on every push/PR.
- Regenerate `requirements.txt` after dependency changes:
  `uv export --no-dev --no-emit-project --no-hashes --format requirements-txt -o requirements.txt`
  (hash-free for reviewable diffs; `uv.lock` stays the reproducible source
  of truth).

## Repository layout

```
ragpipeline/            the ingestion package
  __main__.py           CLI (ingest, ingest-url, crawl,
                        ingest-stackexchange, ingest-youtube,
                        ingest-video, ingest-file, collect, search, ui)
  config.py             YAML config loader
  flow.py               Prefect flows: run_ingest (books) + run_source (web)
  models.py             Document / Chunk / Classification / Record / VideoMeta
  quality.py            language + length filters, content hash
  guardrails.py         fail-fast input validation (urls, documents, config)
  llm.py                OpenAI-compatible chat client + tolerant JSON parse
  medallion.py          bronze/silver/gold layout helpers, safe paths
  logging_setup.py      one configured logger per run (file + console)
  utils.py              slugify
  store.py              LanceDB schema, dedup, search, rerank, expand,
                        format_context, Embedder / HttpEmbedder
  topics.py             topic manifests → per-source CLI args
  events.py             in-process event bus + ring buffer + log handler
  server.py             FastAPI process-UI server (SSE, graph, trigger)
  ui/index.html         the vanilla-JS operator console (single file)
  fetchers/             stackexchange, youtube, url, sitemap, video
  stages/               parse, figures, chunk (paragraph + transcript
                        windowing + small-to-big), classify, verify
ragstore/               read-only consumer SDK (separate package)
topics/                 topic manifests (rf-engineer.yaml)
evals/                  seeded question files (2 stores)
scripts/                eval_retrieval.py · eval_answer.py ·
                        bench_classify.py · secret_scan.py
docs/                   architecture-diagram.html (interactive),
                        LangChain research notes
tests/                  313 tests (+ ragstore/tests/ collected by pytest)
example/                sample book PDF for `ingest` (gitignored, 33 MB)
```

## Known limitations & roadmap

Observed or deliberate — not bugs, but the next upgrades:

- **Vector dimension is fixed at 1024** (bge-m3) at table creation;
  switching embedding models requires re-ingest. Search now *detects* a
  mismatched embedder and raises instead of returning garbage distances —
  but the fix is still a re-ingest.
- **Single GPU slot** — llama-server and the embedding model contend;
  ingest and search don't run concurrently well on one card.
- **Judge-based evals are LLM-dependent** — `eval_answer.py` gates on a
  local judge model; scores shift if you swap it (pin one for comparisons).

Shipped since the last roadmap pass (details in the sections above and in
`TODO.md`'s iteration log): per-source quality view (`/api/quality`),
stage metrics (LLM calls, tokens/s, vectors/s on node sub-lines), entity
co-occurrence graph (`/api/entities/{slug}`), embedding-dimension guard,
fingerprint-validated incremental ingest, the answer-quality eval
harness (`scripts/eval_answer.py`), and per-URL row replacement on
refetch — a web source that shrinks no longer leaves stale rows behind
while documents outside the batch keep their merge protection.