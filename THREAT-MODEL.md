# Threat model: ragpipeline

<!-- threat-model-format: 1 -->

## System

A local-first RAG pipeline: a Python CLI (`python -m ragpipeline`) plus a small SDK
(`ragstore`). It fetches sources (book PDFs, web pages, crawls, StackExchange,
YouTube transcripts), chunks them, classifies/summarizes passages with a local
llama-server, embeds them with bge-m3, and stores rows in per-source LanceDB tables
under `data/<slug>/`. Search ranks vector or hybrid (vector + FTS) hits, optionally
reranks and expands small-to-big context. Everything runs on one operator's machine:
llama-server and the embedder are loopback/local, there is no auth, no network service,
and one tenant. Tests, scripts, docs and `data/` do not ship; `ragpipeline/` and
`ragstore/src/` do.

## Principals

- P1 **the fetched corpus** (least trusted): whatever the web, PDFs, SE and
  YouTube serve — page HTML/text, PDF bytes, transcripts, post bodies. Controls: the
  text that reaches chunking, classify prompts, embeddings and stored rows. Trusted
  for: nothing structural; it is data everywhere downstream.
- P2 **the llama-server reply**: model output parsed as JSON or prose
  (`llm.py::_extract_json`, `parse_classification`). Controls: `kind`, `score`,
  `summary` fields of every classified row, and batch-array shapes. Trusted for:
  nothing — it is an untrusted peer that also sees P1's text inside its prompt.
- P3 **the operator** (most trusted): CLI flags (`--expand`, `--hybrid`, `--k`, urls,
  pdf paths), `config.yaml` keys, and the SDK call arguments of their own application.
  Controls: paths under `data_dir`, batch sizes, query text, ranking knobs. Trusted
  for: local effects on their own machine (single tenant).

## Assets

- A1 **store integrity**: a poisoned or malformed row misleads every later consumer
  model that reads search context.
- A2 **prompt budget**: untrusted or oversized input inflating classify prompts and
  search context (cost, truncation, OOM on big ingests).
- A3 **resume state**: `silver/stages/` checkpoints and `_reconstruct` must survive a
  schema change without silently mis-resuming.
- A4 **consumer-model behaviour**: `format_context` blocks are read by another model;
  injection hygiene there decides whether corpus text can steer the consumer.

## Wanted

- W1 Fetched text that bypasses the quality gate or near-dedup and lands in the gold (assumed)
  store anyway. Where: S1, S3. Why: A1 — one junk row poisons every search from it.
- W2 Model reply parsed into structured fields more leniently than its contract (assumed)
  (a wrong `kind`/`score` stored silently, or a batch array accepted with holes).
  Where: S2. Why: A1 + P2 is untrusted by design.
- W3 A path or directory name built from untrusted input (url slug, pdf (assumed)
  basename) escaping `data_dir` or colliding across sources. Where: S1, S4.
- W4 Passage text that steers the classify prompt's structure — e.g. injected braces (assumed)
  or fences that change what `_extract_json` returns for a batch. Where: S2.
- W5 Unbounded sizes from config or CLI (batch sizes, `--expand N`, `k`) causing OOM (assumed)
  or absurd prompts on the operator's own machine. Where: S3, S4.

## Not wanted

- N1 Multi-tenant isolation and cross-user reads. Reason: single operator, one
  machine; there is no second tenant to isolate from. Source: README "local-first".
- N2 Timing side channels on non-secret values (scores, distances). Reason: local
  loopback tool, nothing secret times anything. Source: deployment fact above.
- N3 Secrets in `config.yaml`. Reason: the file is untracked and gitignored; the
  commit-time secret scan covers everything tracked. Source: `.gitignore`, CI hook.

## Validation

- V1 A finding names its entry point (CLI flag, fetcher, prompt template, SDK call),
  the principal that controls the input, and the sink path from there to the operation.
- V2 Parser and limit findings show the input shape and the limit check that passes or
  is missing; the suggested regression is a `pytest` case under `tests/`.
- V3 An effect only the operator's own configuration can trigger is not a finding
  unless the shipped default (`config.example.yaml`) triggers it too.

## Surfaces

### S1 fetchers
- paths: `ragpipeline/fetchers/**`
- reached by: P1, P3
- input: HTTP bodies, PDF bytes, transcripts, post lists; urls and ids from CLI flags
- invariants:
  - I1 Every fetched source passes the quality gate (`min_chars`, language filter)
    before chunking. Enforced: `ragpipeline/flow.py` (gate call), `ragpipeline/config.py` `Config.min_chars`.
  - I2 The HTTP client bounds every fetch by timeout, and every response
    body is capped at 50 MB (`_get_capped` streams in chunks and raises on
    overflow) — a hostile host cannot stream an unbounded body into memory.
    Enforced: `ragpipeline/fetchers/_common.py` `_http_client`, `_get_capped`.
  - I3 TLS is verified for every fetched URL except loopback/private hosts
    (local-first dev servers); public https keeps httpx's default checks.
    Enforced: `ragpipeline/fetchers/_common.py` `_http_client(url=...)`,
    shared `ragpipeline/utils.py` `is_local_url`.
- sinks: text into the chunker and store; slug/dir names derived from urls

### S2 classify & summarize prompts
- paths: `ragpipeline/stages/classify.py`, `ragpipeline/llm.py`
- reached by: P1 (passage text inside the prompt), P2 (the reply)
- input: passage text + figure captions; model JSON or prose
- invariants:
  - I3 Batch replies are parsed as arrays with per-batch fallback to single calls on
    malformed output. Enforced: `ragpipeline/stages/classify.py` `_parse_batch`.
  - I4 Garbage fields fall back to neutral values, never to stored garbage.
    Enforced: `ragpipeline/llm.py` `parse_classification`.
- sinks: classified rows written to the gold store; batch `max_tokens` headroom

### S3 store & search
- paths: `ragpipeline/store.py`, `ragpipeline/__main__.py`
- reached by: P3 (query, `--k`, `--expand`, `--hybrid`) and every stored row
- input: query text, ranking knobs; rows produced by S1–S2
- invariants:
  - I5 Expansion never crosses source boundaries. Enforced: `ragpipeline/store.py` `expand_context`.
  - I6 Context blocks keep injection hygiene for the consumer model.
    Enforced: `ragpipeline/store.py` `format_context`.
- sinks: LanceDB writes and reads; ranked hits; formatted context

### S4 config & CLI
- paths: `ragpipeline/config.py`, `ragpipeline/__main__.py`
- reached by: P3
- input: `config.yaml` keys, argparse flags
- invariants:
  - I7 Every size knob has a shipped default that is bounded. Enforced: `ragpipeline/config.py` `Config` defaults.
- sinks: `data_dir` paths, batch sizes, ranking pool

### S5 SDK
- paths: `ragstore/src/**`
- reached by: P3's application code through the public API
- input: caller-supplied chunks, classifications, embedders
- invariants:
  - I8 The SDK shares one embedder factory and batching with the pipeline.
    Enforced: `ragpipeline/store.py` `build_embedder`.
- sinks: store writes from external applications

### S6 process UI (operator console)
- paths: `ragpipeline/server.py`, `ragpipeline/events.py`,
  `ragpipeline/ui/index.html`
- reached by: P3 through a localhost browser only — no auth, single operator
  tenant; the page never leaves the machine
- input: trigger POSTs (command + params), ask queries, store slugs;
  bus events fanned out over SSE
- invariants:
  - I9 The ring buffer is bounded (500 events) and slow subscribers drop
    instead of blocking a run. Enforced: `ragpipeline/events.py`
    `EventBus(capacity=500)`.
  - I10 Triggered runs execute in a child process, so an OOM or a hung
    model load kills only the run, never the server; network calls carry
    explicit timeouts (`socket_timeout`, `HF_HUB_ETAG_TIMEOUT`).
  - I11 The UI holds no LLM of its own: answers come from the operator's
    llama-server over HTTP and degrade to context-only on outage.
  - I12 Store-slug path params are contained in `data_dir`: encoded slashes
    never match a route; single-segment traversal (`..`) and symlink escapes
    resolve to empty/404 shapes. Enforced: `ragpipeline/server.py`
    `_safe_slug_root`.
- sinks: spawned child processes, SSE streams, LanceDB reads for the store
  explorer and ask panel

## Global invariants

- G1 A row is written to the gold store only after chunking, classification and
  embedding all succeed for it; resume reconstructs checkpoints by schema, not position.
  Enforced: `ragpipeline/flow.py` (`_reconstruct`, stage loop).- G2 TLS to the LLM endpoint is verified by default; verification is skipped
  only for loopback/private hosts (the local-first llama-server). A public
  `llm_url` keeps httpx's default certificate checks.
  Enforced: `ragpipeline/llm.py` (`_is_local_url`, `_safe_http_client`).
