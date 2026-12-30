# ragpipeline — notes for agents

Local RAG ingestion pipeline + vector knowledge base. Fetch (PDF / URL / crawl / Stack Exchange / YouTube / local video+STT) → quality gate → chunk (small-to-big) → LLM classify & summarize → embed (bge-m3, 1024-dim) → per-source LanceDB store under `data/<slug>/`. Everything local: LLM via any OpenAI-compatible server (`llm_url`, e.g. llama.cpp router on :9931); no cloud keys.

## Environment
- Python >=3.12,<3.14; deps in `.venv` via uv (`uv sync --extra dev`). Always `uv run ...` or `.venv/Scripts/python` — never bare `python`.
- Config: `config.yaml` (copy from `config.example.yaml`). Required keys: `llm_url`, `llm_model`, `embed_model`, `data_dir`. Everything else has defaults in `ragpipeline/config.py`.

## Commands
```bash
.venv/Scripts/python -m pytest -q     # ~313 tests, zero network/LLM (fake transports + fake embedders)
uv run ruff check .                   # conservative lint set from pyproject.toml
uv run python -m ragpipeline <cmd>    # CLI; --help per subcommand
uv run python -m ragpipeline ui --port 8400   # Process UI (live DAG, logs, trigger)
```
CLI: `ingest` (book PDF), `ingest-url`, `crawl`, `ingest-file`, `ingest-stackexchange`, `ingest-youtube [--stt]`, `ingest-video`, `collect topics/<name>.yaml`, `search <query> --book <slug>|--all`, `ui`.

## Layout
- `ragpipeline/flow.py` — the two Prefect flows: `run_ingest` (PDF path) and `run_source` (fetched Documents). Stage checkpoints as JSON in `silver/stages/`; every checkpoint carries a fingerprint (`sourcefp` file hash, `docsfp` doc set, `chunksfp` chunk set) that invalidates stale stages.
- `ragpipeline/stages/` — parse, chunk, classify, figures, verify (transcript proofread).
- `ragpipeline/fetchers/` — url, sitemap, stackexchange, youtube, video; each writes raw snapshots to `bronze/`.
- `ragpipeline/store.py` — embedders (local sentence-transformers / remote HTTP), LanceDB write with merge semantics, vector + hybrid (FTS) search, small-to-big `expand_context`, reranking, `format_context`.
- `ragpipeline/server.py` + `ui/index.html` — FastAPI Process UI; pipeline children run with `RAGPIPELINE_EVENTS_STDOUT=1` and stream events as stdout JSON lines.
- `ragstore/` — **second package**: light read-only SDK (lancedb+pyarrow+httpx only, no torch/prefect), src-layout, editable-installed via `[tool.uv.sources]`; tests in `ragstore/tests/`.
- `topics/*.yaml` — manifests; `collect` runs each source, one failure must not sink the rest.
- `data/` — medallion stores (`bronze/` raw, `silver/stages/` checkpoints, `gold/store.lance` + figures), **gitignored — never commit, never hand-edit**.

## Rules that bite
- **Import order in `flow.py`:** the SSL_CERT_FILE repair must run before `prefect` import (E402 per-file-ignore exists for this; don't "clean up" imports). Same pattern in `tests/conftest.py` and root `conftest.py`.
- **Checkpoint resume:** `_reconstruct()` ignores unknown dataclass keys on purpose — adding/removing fields must not break old checkpoints. Keep that property when touching `models.py`.
- **Store merge semantics** (`store_records`): default merges by `chunk_id` (this batch wins, unreturned rows survive); `replace_sources` drops refetched URLs' old rows; books wipe on source-fingerprint change. Changing this silently corrupts re-ingest behavior — read the docstring first.
- **Search filters:** only whitelisted columns (`_WHERE_COLUMNS`), never free-form SQL; `_check_dim` guards embed-model/store-width mismatch — keep it.
- **`format_context`** carries an injection-hygiene header (chunks may contain prompt-injection text) — never drop or weaken it.
- **Broad `except`s are deliberate** (event bus, stdout pump, log mirror, fetcher retries) and commented in place — don't convert them to narrow catches; BLE001/S110 are deliberately not linted.
- **CLI error contract:** `GuardrailError` → exit 2 with a clean message; unexpected errors log the traceback to run.log and print one line. Don't surface tracebacks to users.
- Tests must stay offline: fake HTTP transports, fake embedders (8-dim), local `PREFECT_HOME`. A test that hits network or a real LLM is a bug.
- Pre-commit hook (`hooks/pre-commit` → `scripts/secret_scan.py`) blocks secret leaks; install via `hooks/install.sh`. Commit before risky edits; keep commits scoped.