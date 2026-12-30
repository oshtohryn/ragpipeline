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
