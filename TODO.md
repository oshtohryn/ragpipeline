# TODO — rag-2

Handoff ledger. Mark `[x]` when done; each item carries enough context to
resume without the session that wrote it. Newest handoff notes at the bottom.

## Left opens (from the video-ingest delivery)

- [x] Annotate `FINAL-REPORT.md` (`~/security-audit/rag-2/run-1/`) — done:
  "Post-audit notes" section records that F-19cf4084ba and X-6aae7a15a4 cited
  reddit code deleted in `4499d23`, and that the other 15 findings stand.
- [x] OOM check before first real STT run — done: 31.9 GB total / 5.1 GB free
  with llama-server holding ~21 GB, so large-v3 (~3 GB + runtime) is risky
  today. Smoke-ran `ingest-video` with `--whisper-model small`: full chain
  worked (STT → proofread verify → classify → embed → store → search). Two
  fixes landed in `7488baa`: pin `av>=12,<19` (PyAV 19 dropped the
  `metadata_errors` kwarg faster-whisper passes) and force
  `device="cpu", compute_type="int8"` (ctranslate2 probes CUDA otherwise).
  Keep `whisper_model = large-v3` as the config default; use `small`/`medium`
  via `--whisper-model` while RAM is tight.

## Process-visibility UI (new feature)

Design doc: `docs/superpowers/specs/2026-12-29-process-ui-design.md`.

- [x] Brainstorm: approaches + pros/cons (see design doc table).
- [x] Research gold standards: SSE is the consensus transport (Windmill,
  Dagu, ZenML, DataFlow); dagre/elkjs only pay off when the graph becomes
  user-defined; vanilla single-file JS beats React Flow in a Python repo with
  no node build.
- [x] Design doc written and committed.
- [ ] Event bus `ragpipeline/events.py` (TDD): publish/fan-out to subscriber
  queues + bounded ring buffer (500 events) for late joiners; logging handler
  mirrors log records into the bus.
- [ ] Wire emissions: `flow.py` stage transitions + every `cmd_*` command
  (stage start/done/failed with run_id, plus video STT and verify passes).
- [ ] Server `ragpipeline/server.py` (FastAPI + uvicorn): `GET /` UI,
  `GET /api/events` SSE with Last-Event-ID resume, `GET /api/runs`,
  `GET /api/analytics`; `python -m ragpipeline ui [--port 8400]`.
  TestClient tests, no network.
- [ ] Graph spec endpoint + inline-SVG DAG in the UI: cycle back-edges
  (verify→fixes, retry→fetch) drawn curved and pulsing when their event
  fires; pending nodes = "what's left".
- [ ] Log pane (SSE-fed) + analytics panel (per-store counts, kind histogram,
  fixes_count totals, quality-gate drops).
- [ ] ui-ux-pro-max design pass on `ragpipeline/ui/index.html`
  (atomicchat-like: soft neutrals, rounded cards, one calm accent, dark-mode
  aware).
- [ ] README section + TODO handoff refresh.

## Handoff notes

### Session of 2026-12-29 (video-ingest delivery + this brainstorm)

- Repo conventions: run tests with `.venv/Scripts/python -m pytest -q`
  (264 expected); after any dependency change run `uv sync --extra dev` or
  pytest disappears from the venv; commits pass a `secret_scan` hook;
  LF→CRLF git warnings are harmless.
- New deps already in place: faster-whisper (+ `av>=12,<19` pin). The UI will
  add fastapi + uvicorn — pure-Python wheels, safe.
- RAM budget matters on this box: llama-server (the agent's model) holds
  ~21 GB; free was 5.1 GB at smoke time. Anything that loads a big model
  (whisper large-v3, bge-m3 embedder) must be checked against free RAM first.
- Smoke artifacts live in `data/`: `smoke-talk.wav` and the
  `vid-smoke-talk` store — keep or delete at will, they are untracked.
- Next session: start with the event bus (first unchecked item above), TDD
  red-first per repo rule; the design doc lists the full task order.