# TODO — rag-2

Handoff ledger. Mark `[x]` when done; each item carries enough context to
resume without the session that wrote it. Newest handoff notes at the bottom.

## Left opens (from the video-ingest delivery)

- [ ] Annotate `FINAL-REPORT.md` (`~/security-audit/rag-2/run-1/`) — two
  findings cite code deleted by the reddit removal (F-19cf4084ba at
  `reddit.py:229`, X-6aae7a15a4 at `__main__.py:95`); add a note that the
  cited lines are gone and what replaced them.
- [ ] OOM check before first real STT run — large-v3 weights ~3 GB + runtime;
  check free RAM and running processes first, stop unneeded ones, pick a
  smaller whisper model if tight; smoke-run `ingest-video` end to end once.

## Process-visibility UI (new feature)

- [ ] Brainstorm: approaches + pros/cons for a local near-real-time process
  UI (DAG-with-cycles view, logs, analytics).
- [ ] Research gold standards (Prefect/Airflow UIs, SSE vs WebSocket, DAG
  layout libs) via web search; adopt one instead of hand-rolling if better.
- [ ] Design doc in `docs/superpowers/specs/` (atomicchat-style design via
  ui-ux-pro-max skill).
- [ ] Implement: local server streaming stage events + logs + analytics.
- [ ] UI implementation with ui-ux-pro-max design pass.

## Handoff notes

_(appended by each session that finishes work)_