# ragpipeline — notes for agents

Local RAG ingestion pipeline + vector knowledge base: fetch (PDF/URL/crawl/StackExchange/YouTube) → parse → quality gate → chunk → classify & summarize → embed (bge-m3) → per-source LanceDB gold stores under `data/`. Fully local: LLM via any OpenAI-compatible server (`llm_url`, default llama.cpp router on 9931), no cloud keys.

## Environment
- Python >=3.12,<3.14. Deps in `.venv` (uv). Use `uv run ...` or `.venv/Scripts/python` directly — never bare `python`.
- Setup: `uv sync --extra dev` (creates `.venv` from `uv.lock`).
- Config: copy `config.example.yaml` → `config.yaml`; it holds `llm_url`, `llm_model`, `embed_model`, quality-gate and batch knobs.

## Commands
```bash
.venv/Scripts/python -m pytest -q        # full suite (~313 tests), no network/LLM needed
uv run ruff check .                      # lint (conservative rule set in pyproject.toml)
uv run python -m ragpipeline --help      # CLI entry point
uv run python -m ragpipeline ui --port 8400   # Process UI
```

## Layout
- `ragpipeline/` — package: `flow.py` (Prefect pipeline), `stages/` (parse, chunk, classify, figures, verify), `store.py`, `server.py`, `fetchers/`.
- `ragstore/` — second package (SDK for querying stores), editable-installed via `[tool.uv.sources]`; its tests live in `ragstore/tests/`.
- `topics/*.yaml` — manifests bundling many sources behind one `collect` command.
- `evals/` — retrieval eval JSONL; `scripts/` — bench/eval/secret-scan helpers.
- `data/` — medallion stores (bronze/silver/gold LanceDB), **gitignored — never commit, never edit by hand**.

## Rules
- Tests use fake HTTP transports and fake embedders — keep them that way; no test may hit the network or a real LLM.
- Broad `except` sites are deliberate (event bus, log mirror, fetcher retries) and commented in place — don't "fix" them into BLE001/S110 violations.
- Re-ingest merges on `chunk_id`; a replaced PDF replaces the whole store — mind this when touching `store.py`.
- Pre-commit hook exists (`hooks/pre-commit`); commit before risky edits, keep commits scoped.