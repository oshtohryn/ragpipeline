# TODO — rag-2

Handoff ledger. Mark `[x]` when done; each item carries enough context to
resume without the session that wrote it. Newest handoff notes at the bottom.

## Left opens (from the video-ingest delivery)

- [x] Annotate `FINAL-REPORT.md` (`~/security-audit/rag-2/run-1/`) — done:
  "Post-audit notes" section records that F-19cf4084ba and X-6aae7a15a4 cited
  reddit code deleted in `4499d23`, and that the other 15 findings stand.
- [x] OOM check + real large-v3 run — done: 31.9 GB total / 5.1 GB free with
  llama-server holding ~21 GB, so large-v3 (~3 GB) was risky; smoke-ran with
  `small` first, then ran the **real default large-v3** end to end in 2m20s
  (weights download included), clean transcript, `fixes_count: 0`. Two fixes
  landed in `7488baa`: pin `av>=12,<19` (PyAV 19 dropped the
  `metadata_errors` kwarg faster-whisper passes) and force
  `device="cpu", compute_type="int8"` (ctranslate2 probes CUDA otherwise).

## Process-visibility UI — shipped this session

(The process-UI design doc lived in the repo's superpowers specs;
removed from the tree during repo hygiene cleanup — the shipped code and
README section are the source of truth now.)

- [x] Brainstorm + research: SSE is the consensus transport (Windmill, Dagu,
  ZenML, DataFlow); hand-placed SVG beats a layout lib for a fixed 10-node
  graph; vanilla single-file JS beats React Flow in a Python repo.
- [x] Event bus `ragpipeline/events.py`: publish/fan-out + bounded ring
  (500) for late joiners; capped subscriber queues drop instead of blocking;
  `BusLogHandler` mirrors log records into the bus.
- [x] Emissions wired: every flow stage transition (`parse/figures/chunk/
  classify/embed/store/quality`) in both flows, checkpoint skips emit
  `cached=true`, plus `stt`/`verify` in `cmd_ingest_video` and run
  start/done around every CLI command.
- [x] Server `ragpipeline/server.py` + `ui` subcommand: `/` UI, `/api/events`
  SSE with resume, `/api/graph`, `/api/analytics`, `/api/store/{slug}`,
  `/api/ask`, `POST /api/trigger` (background thread). 5 TestClient tests.
- [x] UI `ragpipeline/ui/index.html`: inline-SVG DAG with pulsing cycle
  self-loop, live log pane, analytics table, trigger form with explained
  parameter pickers, LanceDB explorer, Ask panel (query → hybrid search →
  the context an LLM receives). Verified in Chrome DevTools: replay-on-
  reload shows per-stage results; triggered run streamed live; store click
  and ask panel return real records.
- [x] Design pass: dark-mode tokens, focus-visible outlines, level-coloured
  log lines, empty states, responsive single column under 900px.
- [x] README section + command example.

## Open (candidate next work)

- [x] Archify diagram now shows the UI surface: new "Ask & observe" stage
      with `Ask → LLM context`, `Finish` and `Process UI` nodes
      (`docs/architecture-diagram.html`, 0 warnings). The book branch
      (`parse`) is deliberately left out of the diagram — its corridor
      costs 9 layout warnings; README + live DAG document it instead.
- [x] `/api/ask` now calls the LLM itself: one call returns `{uk, en}`
      answers over the formatted context; outage degrades to context-only.
      The Finish node marks the session end once the answer renders.
- [x] Source-quality view — shipped: `/api/quality` groups every store's
      rows by `source` and scores trust = 55% mean classification score +
      25% non-thin share + 20% exp(-fixes/record); components returned and
      shown on hover, banded high/medium/low. UI: "Source quality" card in
      the right column, refreshed after every run. Test:
      `test_quality_ranks_good_source_above_bad`.
- [x] Richer metrics per stage — shipped: `LLMClient.stats` accumulates
      calls/wall-seconds/prompt+completion tokens (usage from llama-server;
      failed attempts never count), `Embedder.last_stats` records texts+secs
      per embed call. Both flows emit them on the done events, so classify
      shows `calls=… llm_s=… tokps=…` and embed `emb_s=… vecps=…` on node
      sub-lines and progress rows. Tests: `test_stats_track_calls_tokens_
      and_seconds`, `test_embedder_records_throughput_stats`,
      `test_metric_helpers_shape`.
- [x] LanceDB entity/relation graph — shipped (MVP): `/api/entities/{slug}`
      sends the top-scoring chunks to the local LLM in one batched call
      (cached per store+row-count; degraded answers are never cached),
      builds mention-count nodes + co-occurrence edges, and each node
      carries its chunks with sources. UI: "Entities" button under the
      store frame → pills → click shows chunk ids, sources, snippets and
      "appears with" links. Tests:
      `test_entities_cooccurrence_and_source_detail`,
      `test_entities_degrade_without_llm`.

## Handoff notes

### Session of 2026-12-29 (process UI)

- Run the UI: `.venv/Scripts/python -m ragpipeline ui --port 8400`, open
  http://127.0.0.1:8400. The server reads `ui/index.html` per request, so UI
  edits need no restart; Python edits do (kill python.exe and relaunch).
- Gotchas found the hard way this session:
  - `setup_logging` sets `propagate=False`, so a root log handler sees
    nothing — attach mirrors to the `ragpipeline`/`prefect` loggers.
  - There is **no loguru** in this venv (prefect 3 dropped it); logs are
    stdlib logging only.
  - `load_config(path)` takes a required positional path — never pass None.
  - Chrome DevTools tabs here get closed between calls; reopen with
    new_page and batch checks into one evaluate_script call.
- Test suite: **273 passed** (264 + 4 events + 5 server). Run
  `.venv/Scripts/python -m pytest -q`; after dependency changes
  `uv sync --extra dev`.
- **uv workflow, not conda**: run `uv sync --extra dev` and
  `uv run python -m ragpipeline …` with conda *not* activated. Conda's
  activation sets `SSL_CERT_FILE` to `$CONDA_PREFIX/ssl/cacert.pem` while
  the bundle lives under `Library/ssl/`, so uv warns "Invalid
  SSL_CERT_FILE"; and bare `python` under a conda prompt is conda's
  interpreter, which lacks the project deps (the ModuleNotFoundError for
  lancedb/yaml). `--native-tls` is deprecated — use `--system-certs`.
- RAM budget still matters on this box: llama-server holds ~21 GB; free was
  ~5 GB. large-v3 fits but leaves little headroom — `small`/`medium` via
  `--whisper-model` when something else needs memory.
## Shipped this round (post v3 graph)
- **Sequential fetch→stt**: the fetcher emits `fetch done` when audio is on
  disk / transcript in hand, and the whisper closure emits its own
  `stt running/done/failed` — the DAG no longer shows fetch and stt
  running at once (verified: `fetch done · 4s` → `stt done · 35s`).
- **Layout**: Ask-a-store card moved under the pipeline DAG; live logs &
  progress pushed below it (single operator column: DAG → Ask → Logs).
- **Type-aware branches**: fetch now fans out to stt / parse / quality per
  what the source needs; legend under the graph spells out each chain;
  off-path branch edges stay dimmed and a stage lights only its next edge.
- **Honest timings**: bus stamps `secs` on done events (a tab that reloads
  mid-run no longer reports `done · 0s`); progress rows seed `start` when
  replayed without the running event (no more `NaNs`).
- **Stall guards**: yt-dlp `socket_timeout: 15`, child env
  `HF_HUB_ETAG_TIMEOUT=10` — a hung network call can no longer freeze a
  run silently; child runs mirror log records into the bus (log pane works
  for triggered runs).
- **Original text**: `/api/store/{slug}/raw` lists bronze originals; the
  store frame shows them as collapsible `original: … · N chars` panels.
- **Bilingual answers**: `/api/ask` asks the local LLM once for
  `{uk, en}`; both render under the answer box; llama-server outage
  degrades to context-only (`answer: null`).
- **Finish node**: terminal DAG node after `ai`. `/api/ask` publishes
  `finish running` ("waiting for LLM answer…") before the LLM call and
  `finish done` (blocks=N) with the response, so the node breathes exactly
  while the answer is in flight and completes when it reaches the ask box;
  the `ai→finish` edge lights with the rendered answer. Test:
  `test_ask_finishes_run_on_llm_answer`. Suite: 280 passed.

## Iteration log — session of 2026-12-30 (audit → doc sync → fixes)

User directive: update all project docs with actuals, then execute the
improvement plan one by one autonomously; log every iteration (done /
todos / observations) and add new todos as they arise.

- **Iteration 1 — baseline + audit.** `pytest -q` → **293 passed** (45.7s;
  trailing Prefect `EventsWorker` logging-handler noise is pre-existing and
  harmless). Zero TODO/FIXME markers in code; every ledger item `[x]`.
  Confirmed stale doc claims: README roadmap lists the quality view, stage
  metrics and entity graph as missing though all shipped;
  `docs/langchain-comparison.md` (written Dec 7) lists structure-aware
  splitting, small-to-big and an `as_retriever()` adapter as missing though
  all exist in code.
- **Iteration 2 — embedding-dimension guard.** `_check_dim(table, vec, where)`
  added to `ragpipeline/store.py`, wired into `search()` and
  `search_hybrid()`: reads the table's `vector` field width from the Lance
  schema, silently skips when introspection fails, else raises `ValueError`
  naming both widths with a fix suggestion. Mirrors ragstore's existing
  guard — a mismatched embedder previously returned garbage distances.
  Tests: `WrongDimEmbedder` + 3 cases in `tests/test_store.py` (also added
  the missing `import pytest`). Store suite: 50 passed.
- **Iteration 3 — incremental-ingest fingerprinting.**
  - Done: `docsfp.json` (sorted per-doc sha256 of `doc_id|url|text`) now
    validates the chunks checkpoint in `run_source` — re-crawling a source
    whose fetch grew no longer silently drops new documents.
    `chunksfp.json` validates classifications checkpoints in **both** flows
    (stale summaries can't pair with re-chunked text). `sourcefp.json`
    (streaming sha256 of PDF bytes) detects a book replaced at the same
    path/slug → wipes stale stage checkpoints and **replaces** (not merges)
    the gold store. Legacy stores: web sources re-run unverifiable
    checkpoints (the bug fix); book stores are trusted once, fingerprint
    recorded for future runs.
  - Bug found en route: near-dedup's 0.97 dot threshold was meaningless for
    unnormalized vectors — `HttpEmbedder` returned raw endpoint vectors, so
    *any* two records looked like near-duplicates (dot ≈ 256 at 1024 dims).
    Fixed at both levels: `dedup_records` L2-normalizes defensively;
    `HttpEmbedder.embed` now normalizes to match the local `Embedder`
    contract (fixes remote near-dedup *and* search ranking).
  - Test infra: `FakeClient` is batch-aware (returns JSON arrays for batch
    prompts); previously a batch response fell back to one call per chunk,
    inflating `.calls` and masking the real batching path.
  - Tests: +4 in `tests/test_flow.py` (`picks_up_new_documents` regression,
    `legacy_checkpoint_reruns_chunks`, `unchanged_docs_skip_llm`,
    `pdf_change_discards_stages`); resume test updated to the new checkpoint
    format with a `calls == 0` assertion; HttpEmbedder tests assert
    normalized vectors. **Suite: 300 passed.**
  - Observations: chunk ids are renumbered globally on re-chunk, so a web
    source that *shrinks* leaves stale rows under old ids (merge keeps them)
    — append-grew cases are clean; see new todo. `run_ingest`'s classify now
    verifies `chunksfp` too (consistency with the source path).
  - New todos arising:
    - [x] Stable per-document chunk ids — **superseded by iteration 7**:
      per-URL row replacement fixes the shrink gap without changing the id
      scheme (content-hash ids would orphan existing eval files + stores).
    - [x] Doc sync — done in iteration 4.
    - [x] Answer-quality eval harness — done in iteration 5.
    - [x] Cleanup — done in iteration 6 (`nul` removed; log rotation added).
- **Iteration 4 — doc sync (actuals).** README: mermaid gold label +
  per-source bullet now state replaced-PDF → wholesale replace; checkpoint
  paragraph + data-layout tree document `docsfp/chunksfp/sourcefp`
  fingerprints; test counts 293→300 (both places); roadmap rewritten —
  dimension guard noted as shipped, stale "no quality view / metrics /
  entity graph" bullets replaced by a "shipped since last pass" note plus
  two honest open items (stale rows on shrink; no answer-quality evals).
  `docs/langchain-comparison.md` §1 table: structure-aware splitting,
  small-to-big, `as_retriever()`, reranking, eval harness and injection
  hygiene rows corrected to match §3 and the code. `notes.md` checked —
  sample content, nothing stale. Suite still **300 passed** (docs only).
- **Iteration 5 — answer-quality eval harness.** `scripts/eval_answer.py`:
  same `evals/*.jsonl` question files → hybrid search → grounded answer →
  LLM judge scores `faithful` (claims supported by context) + `relevant`,
  gates on mean faithfulness (`--fail-under`, default 0.5), `--verbose`
  per-question rows. Reuses `eval_retrieval.load_questions/_resolve_store`;
  dead server / unparseable judge scores the question 0, never crashes.
  This closes LangChain's strongest recommendation (answer-quality evals)
  that was missing from the repo. Tests: `tests/test_eval_answer.py` ×4
  (judge parse/clamp/degrade, end-to-end, error→zero, main gate both ways).
  README: evals section documents the harness; roadmap bullet replaced;
  layout + counts updated (304). **Suite: 304 passed; `uvx ruff check .`
  clean** (fixed W292/I001 in new files).
- **Iteration 6 — workspace + log hygiene.** Stray `nul` (Windows reserved
  name, created by a bad redirect) removed via the `\\?\` path prefix; both
  it and `ragpipeline.log` were already gitignored/untracked. The global CLI
  log grew unbounded across invocations (2.2 MB at audit time):
  `setup_logging` gained an opt-in `max_bytes` → `RotatingFileHandler`
  (5 MB × 2 backups, wired in `__main__.py`); per-run `run.log` files keep
  the plain handler by design. `.gitignore` covers `ragpipeline.log.*`.
  Test: rotation bounded + logging continues after rollover. Caught and
  fixed my own bug en route (`logging.RotatingFileHandler` →
  `logging.handlers.RotatingFileHandler`; it broke 32 tests at import time
  before the fix — full suite green again). **Suite: 305 passed, ruff clean.**
- **Iteration 7 — per-URL row replacement (shrink gap closed).** The ledger
  todo from iteration 3: a web source that *shrinks* left stale rows under
  renumbered ids. Fixed without touching the id scheme — `store_records`
  gained `replace_sources`: in merge mode, existing rows whose `source_url`
  is in the set are dropped before the chunk_id merge; the web `t_store`
  passes the URLs of the documents this run actually fetched. Refetched
  documents replace wholesale (even when smaller); documents outside the
  batch keep merge protection; books untouched (no source_url → pure
  merge, classification-incompleteness guard intact). Tests: +2 store
  (replace drops stale rows / no-replace keeps merge), +1 flow end-to-end
  (two-URL refetch subset). README: roadmap bullet removed, shipped note
  added, counts 304→308. **Suite: 308 passed, ruff clean.**
- **Iteration 8 — TLS verification scoped to local hosts.** Audit follow-up:
  `LLMClient` built its httpx transport with `verify=False` unconditionally —
  a public `llm_url` would have silently disabled certificate checks (MITM
  surface the threat model never covered). `_is_local_url` + 
  `_safe_http_client(base_url)` now skip verification only for loopback /
  private / `.local` hosts (the local-first llama-server); public endpoints
  keep httpx defaults. Garbage/empty hostname defaults to the safe side
  (caught by test: `urlparse("not a url").hostname == ""`). THREAT-MODEL.md
  gains invariant G2. Tests: +2 (`test_llm.py`). README counts 308→310.
  **Suite: 310 passed, ruff clean.**
- Observations (no action): store merge loads the whole old table via
  `to_arrow().to_pylist()` — deliberate: it normalizes legacy-schema rows to
  the current Record shape before rewrite; a delete-predicate approach would
  break that compatibility path. Prefect EventsWorker handler noise at pytest
  exit remains pre-existing/harmless.
- **Iteration 8b — fetcher TLS (same hazard, bigger surface).** The sweep
  after iteration 8 found `fetchers/_common.py` disabling verification for
  *every* fetched URL — all public crawls were MITM-exposed. `is_local_url`
  moved to `ragpipeline/utils.py` (shared by llm + fetchers);
  `_http_client(http, timeout, url=)` skips verification only for
  loopback/private hosts; sitemap/url call sites pass their URL (the
  StackExchange API client stays verified — public host). Injected
  `http=` test fakes bypass the policy untouched. THREAT-MODEL.md gains
  I3 under S1. Tests: +1 (`test_fetchers.py`). **Suite: 311 passed, ruff clean.**
- **Iteration 9 — server slug containment.** Audit follow-up: `/api/store`,
  `/api/entities`, `/api/store/{slug}/raw` built `data_dir/<slug>` from URL
  params with no validation. Encoded slashes 404 at routing, but
  single-segment `..` and symlink escapes reached the filesystem. New
  `_safe_slug_root(slug, base)` guard (separator/`..` reject + resolve()
  containment check) wired into all three endpoints; traversal now yields
  the endpoints' existing empty shapes. THREAT-MODEL.md gains I12 under S6.
  Test: +1 (`test_server.py`, pins the guard + route behaviour).
  **Suite: 312 passed, ruff clean.**
- New todo arising (from iteration 9 sweep) — **shipped in iteration 10**:
  - [x] Response-size cap for fetchers (THREAT-MODEL S1/I2's documented
    open gap: "a hostile host can still stream an unbounded body"). Design
    sketch: `_get_capped(client, url, max_bytes)` in `fetchers/_common.py`
    via `client.stream` + chunk accumulation; 5 call sites (url.py ×1,
    sitemap.py ×3, stackexchange.py ×1); `tests/fetchers_helpers.FakeHTTP`
    needs a `.stream` context manager. Alternative with zero test churn:
    custom httpx transport wrapping the response stream (fakes bypass it
    automatically) — verify against the installed httpx version first.
- **Iteration 10 — response-size cap (S1/I2 gap closed).** `_get_capped`
  in `fetchers/_common.py`: streams via `client.stream`, accumulates chunks,
  raises `ValueError` past 50 MB (`MAX_FETCH_BYTES`); duck-typed
  `_CappedResponse` (status_code/text/json — all the call sites read). All
  five `client.get` sites switched (url ×1, sitemap ×3, stackexchange ×1);
  every site already treats fetch errors as failures. Test fakes extended
  (`FakeHTTP.stream`, `FakeResponse.iter_bytes`; json-only fakes now carry
  their bytes — caught by the SE suite's retry wrapper). THREAT-MODEL I2
  rewritten: cap shipped. Tests: +1 (ok + overflow). **Suite: 313 passed,
  ruff clean.**
