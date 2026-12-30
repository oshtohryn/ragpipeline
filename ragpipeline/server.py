"""Local web server for the process-visibility UI.

Serves one vanilla-JS page (`ui/index.html`) plus a small JSON/SSE API:

- ``GET /api/events``     SSE stream of bus events (stage states + logs),
                          resumable via ``last_event_id``.
- ``GET /api/graph``      the pipeline DAG spec, cycles included.
- ``GET /api/analytics``  per-store record counts, kind histograms and
                          fixes totals read live from LanceDB.
- ``GET /api/quality``    per-source trust heuristic (components shown).
- ``GET /api/entities/{slug}`` on-demand entity/relation graph for a store.
- ``GET /api/store/{slug}`` sample records for the entity explorer.
- ``GET /api/ask``        query → hybrid search → formatted context: what
                          an LLM would actually receive from a store.
- ``POST /api/trigger``   start a pipeline command in a background thread.

Single operator tenant, localhost only, no auth in v1.
"""
import json
import queue
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse

from ragpipeline.events import bus as _default_bus
from ragpipeline.medallion import gold_store_path

UI_DIR = Path(__file__).parent / "ui"

# The DAG the UI draws. Cycle edges (verify self-loop) are drawn curved and
# pulse when their event fires; pending nodes answer "what is left".
GRAPH = {
    "nodes": [
        {"id": "start", "label": "Start",
         "hint": "run entry: the branch this command takes (params shown on node)"},
        {"id": "fetch", "label": "Fetch",
         "hint": "url / crawl / file / stackexchange / youtube"},
        {"id": "stt", "label": "Speech-to-text",
         "hint": "video files → timestamped transcript (faster-whisper)"},
        {"id": "verify", "label": "Proofread verify",
         "hint": "local LLM lists mishearings; fixes applied, re-proofs"},
        {"id": "quality", "label": "Quality gate",
         "hint": "min_chars + language filter before chunking"},
        {"id": "parse", "label": "Parse PDF",
         "hint": "book path only: text + figures extraction"},
        {"id": "figures", "label": "Extract figures",
         "hint": "book path only"},
        {"id": "chunk", "label": "Chunk (small-to-big)",
         "hint": "~300-token children indexed, ~1500-token parents returned"},
        {"id": "classify", "label": "Classify",
         "hint": "local LLM assigns kind + ranks relevance"},
        {"id": "embed", "label": "Embed",
         "hint": "bge-m3, 1024-dim vectors"},
        {"id": "store", "label": "Store",
         "hint": "LanceDB table under data/<slug>/gold"},
        {"id": "ai", "label": "Ask → LLM context",
         "hint": "formats retrieved chunks into the prompt your qwen4 receives"},
        {"id": "finish", "label": "Finish",
         "hint": "session over: run stored and the LLM answer on screen"},
    ],
    "edges": [
        {"from": "start", "to": "fetch"},
        # fetch branches on what the source needs before chunking:
        # audio/video → whisper; PDF book → parse+figures; web pages and
        # youtube captions arrive ready for the quality gate
        {"from": "fetch", "to": "stt"},
        {"from": "fetch", "to": "parse"},
        {"from": "fetch", "to": "quality"},
        {"from": "stt", "to": "verify"},
        {"from": "verify", "to": "verify", "cycle": True},
        {"from": "verify", "to": "quality"},
        {"from": "parse", "to": "figures"},
        {"from": "figures", "to": "chunk"},
        {"from": "quality", "to": "chunk"},
        {"from": "chunk", "to": "classify"},
        {"from": "classify", "to": "embed"},
        {"from": "embed", "to": "store"},
        {"from": "store", "to": "ai"},
        {"from": "ai", "to": "finish"},
    ],
}

# Parameter pickers for POST /api/trigger: name → (flag, help text).
TRIGGER_PARAMS = {
    "ingest-url": {"positional": ["url"], "flags": {}},
    "ingest-file": {"positional": ["path"], "flags": {}},
    "ingest-video": {"positional": [], "flags": {
        "path": "--path", "whisper_model": "--whisper-model"}},
    "ingest-youtube": {"positional": ["urls"], "flags": {
        "channel": "--channel", "max_videos": "--max-videos",
        "stt": "--stt"}},
    "ingest-stackexchange": {"positional": [], "flags": {
        "site": "--site", "tagged": "--tagged", "max": "--max"}},
    "crawl": {"positional": ["url"], "flags": {
        "max_pages": "--max-pages", "delay": "--delay"}},
}


def _safe_slug_root(slug: str, base: Path) -> Path | None:
    """Resolve ``base/<slug>`` only when the slug cannot escape it.

    Defense in depth against path traversal through URL parameters: the
    server is loopback-only, but a hostile page or local process must not
    read arbitrary directories through these endpoints (symlinks included,
    via resolve())."""
    if not slug or "/" in slug or "\\" in slug or ".." in slug:
        return None
    root = (base / slug).resolve()
    try:
        root.relative_to(base.resolve())
    except ValueError:
        return None
    return root


def create_app(bus=None, data_dir=None):
    bus = _default_bus if bus is None else bus
    app = FastAPI(title="ragpipeline process UI")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (UI_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/graph")
    def graph():
        return GRAPH

    @app.get("/api/commands")
    def commands():
        return {"commands": sorted(TRIGGER_PARAMS)}

    @app.get("/api/events")
    def events(last_event_id: int = 0, max_events: int | None = None):
        q = bus.subscribe()
        replayed = bus.replay(last_event_id)

        def stream():
            sent = 0
            try:
                for ev in replayed:
                    yield _sse(ev)
                    sent += 1
                    if max_events and sent >= max_events:
                        return
                while True:
                    try:
                        ev = q.get(timeout=15)
                    except queue.Empty:
                        yield ": keepalive\n\n"   # comment keeps proxy open
                        continue
                    yield _sse(ev)
                    sent += 1
                    if max_events and sent >= max_events:
                        return
            finally:
                bus.unsubscribe(q)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/api/analytics")
    def analytics():
        root_dir = data_dir
        if root_dir is None:
            from ragpipeline.config import load_config
            root_dir = load_config("config.yaml").data_dir
        root = Path(root_dir)
        stores = []
        if root and root.is_dir():
            for child in sorted(root.iterdir()):
                db = gold_store_path(child)
                if not (child / "gold" / "store.lance").exists():
                    continue
                import lancedb
                table = lancedb.connect(str(db)).open_table("chunks")
                rows = table.to_arrow().to_pylist()
                kinds: dict = {}
                fixes = 0
                for r in rows:
                    kinds[r.get("kind") or "?"] = kinds.get(
                        r.get("kind") or "?", 0) + 1
                    fixes += int(r.get("fixes_count") or 0)
                stores.append({"slug": child.name, "records": len(rows),
                               "kinds": kinds, "fixes": fixes})
        return {"stores": stores}

    @app.get("/api/quality")
    def quality():
        """Per-source trust heuristic across every store: how much bad
        information this source is likely to contribute. Components are
        returned alongside the score so a low trust is explainable."""
        root_dir = data_dir
        if root_dir is None:
            from ragpipeline.config import load_config
            root_dir = load_config("config.yaml").data_dir
        out = []
        root = Path(root_dir) if root_dir else None
        if root and root.is_dir():
            for child in sorted(root.iterdir()):
                if not (child / "gold" / "store.lance").exists():
                    continue
                import lancedb
                rows = lancedb.connect(str(gold_store_path(child))) \
                    .open_table("chunks").to_arrow().to_pylist()
                by_src: dict = {}
                for r in rows:
                    by_src.setdefault(r.get("source") or child.name, []) \
                        .append(r)
                for src, srows in by_src.items():
                    out.append({"slug": child.name, "source": src,
                                **_source_quality(srows)})
        out.sort(key=lambda d: (-d["trust"], -d["records"]))
        return {"sources": out}

    @app.get("/api/entities/{slug}")
    def entities(slug: str, limit: int = 30):
        """Entity/relation graph for one store, extracted on demand.

        Top-scoring chunks go to the local LLM in one batched call;
        entities become nodes (count = mentions), co-occurrence within a
        chunk becomes an edge. Each node carries the chunks it appears
        in with their source — what the LLM actually reads from them.
        Degrades to an empty graph with an error note when llama-server
        is down; results cached per (store, row count).
        """
        from ragpipeline.config import load_config
        cfg = load_config("config.yaml")
        root = _safe_slug_root(slug, Path(data_dir or cfg.data_dir))
        if root is None or not (root / "gold" / "store.lance").exists():
            return {"slug": slug, "nodes": [], "edges": []}
        import lancedb
        rows = lancedb.connect(str(gold_store_path(root))) \
            .open_table("chunks").to_arrow().to_pylist()
        if not rows:
            return {"slug": slug, "nodes": [], "edges": []}
        key = (slug, len(rows), limit)
        if key in _ENTITY_CACHE:
            return _ENTITY_CACHE[key]
        sample = sorted(rows, key=lambda r: -(r.get("score") or 0))[:limit]
        blocks = "\n\n".join(
            f"{i + 1}: {(r.get('text') or '')[:400]}"
            for i, r in enumerate(sample))
        payload: dict = {"slug": slug, "nodes": [], "edges": []}
        bus.publish({"kind": "log", "level": "INFO",
                     "line": f"[entities] extracting from {len(sample)} chunks"})
        try:
            from ragpipeline.llm import LLMClient
            got = LLMClient(cfg).chat_json(
                "You extract named entities. Reply with JSON only.",
                "Extract the named entities (people, organizations, "
                "technologies, key concepts) from each numbered passage. "
                "Reply with ONLY a JSON array: "
                '[{"n": 1, "entities": ["..."]}, ...]\n\n' + blocks,
                max_tokens=64 * len(sample) + 128)
        except Exception as exc:
            bus.publish({"kind": "log", "level": "WARNING",
                         "line": f"[entities] LLM unavailable: {str(exc)[:120]}"})
            payload["error"] = f"LLM unavailable: {str(exc)[:160]}"
            _ENTITY_CACHE[key] = payload
            return payload
        nodes: dict = {}
        edges: dict = {}
        for i, r in enumerate(sample):
            item = got[i] if isinstance(got, list) and i < len(got) else None
            names = item.get("entities") if isinstance(item, dict) else None
            if not isinstance(names, list):
                continue
            seen_here: set = set()
            for name in names:
                if not isinstance(name, str):
                    continue
                disp = name.strip()[:60]
                if len(disp) < 2:
                    continue
                k = disp.lower()
                if k in seen_here:
                    continue
                seen_here.add(k)
                node = nodes.setdefault(
                    k, {"name": disp, "count": 0, "chunks": []})
                node["count"] += 1
                node["chunks"].append(
                    {"chunk_id": r.get("chunk_id"),
                     "source": r.get("source") or slug,
                     "snippet": (r.get("text") or "")[:200]})
                for other in seen_here - {k}:
                    ekey = tuple(sorted((k, other)))
                    edges[ekey] = edges.get(ekey, 0) + 1
        payload["nodes"] = sorted(nodes.values(), key=lambda nd: -nd["count"])
        payload["edges"] = [
            {"a": nodes[a]["name"], "b": nodes[b]["name"], "n": n}
            for (a, b), n in sorted(edges.items(), key=lambda kv: -kv[1])]
        bus.publish({"kind": "log", "level": "INFO",
                     "line": f"[entities] {len(payload['nodes'])} entities, "
                             f"{len(payload['edges'])} links"})
        _ENTITY_CACHE[key] = payload
        return payload

    @app.get("/api/store/{slug}")
    def store(slug: str, limit: int = 5):
        import lancedb

        from ragpipeline.config import load_config
        cfg = load_config("config.yaml")
        root = _safe_slug_root(slug, Path(cfg.data_dir))
        if root is None or not (root / "gold" / "store.lance").exists():
            return {"slug": slug, "records": []}
        db = gold_store_path(root)
        table = lancedb.connect(str(db)).open_table("chunks")
        rows = table.to_arrow().to_pylist()[:limit]
        keep = ("chunk_id", "kind", "source", "title", "text", "fixes_count",
                "parent_id", "score")
        bronze_dir = root / "bronze"
        n_bronze = (sum(1 for p in bronze_dir.rglob("*") if p.is_file())
                    if bronze_dir.exists() else 0)
        stages_dir = root / "silver" / "stages"

        def _stage_n(name: str) -> int:
            p = stages_dir / f"{name}.json"
            return len(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else 0

        layers = {"bronze": n_bronze,
                  "silver_chunks": _stage_n("chunks"),
                  "silver_classifications": _stage_n("classifications"),
                  "gold": table.count_rows()}
        return {"slug": slug, "layers": layers,
                "records": [{k: r.get(k) for k in keep if r.get(k) is not None}
                            for r in rows]}

    @app.get("/api/ask")
    def ask(q: str, store: str = "", limit: int = 3):
        """Query → hybrid search → formatted context: the LLM's view."""
        from ragpipeline.config import load_config
        from ragpipeline.store import build_embedder, format_context
        cfg = load_config("config.yaml")
        embedder = build_embedder(cfg.embed_model, cfg.embed_url,
                                  cfg.embed_dim, cfg.embed_batch_size)
        slug = store or _first_store(cfg.data_dir)
        if not slug:
            return {"query": q, "store": None, "hits": [], "context": ""}
        from ragpipeline.store import search_hybrid
        db = gold_store_path(Path(cfg.data_dir) / slug)
        recs = search_hybrid(db, embedder, q, k=limit)
        hits = [{"chunk_id": r.chunk_id, "kind": r.kind,
                 "text": r.text[:400]}
                for r in recs]
        context = format_context(recs)
        # answer in both languages: the question's language first, English
        # as the translation. Retrieval alone is cross-lingual (bge-m3),
        # but the stored chunks are not — this closes that gap.
        # the Finish node breathes while the LLM call is in flight: it is
        # only done once the answer actually reaches the ask-a-store box
        bus.publish({"stage": "finish", "state": "running",
                     "kind": "waiting for LLM answer…"})
        answer = None
        try:
            from ragpipeline.llm import LLMClient
            answer = LLMClient(cfg).chat_json(
                "Answer the question from CONTEXT only. Reply JSON "
                '{"uk": "<answer in Ukrainian>", '
                '"en": "<the same answer in English>"}',
                f"CONTEXT:\n{context}\n\nQUESTION: {q}", max_tokens=500)
        except Exception:
            answer = None   # llama-server down must not sink the ask
        bus.publish({"stage": "finish", "state": "done",
                     "blocks": 2 if answer else 0})
        return {"query": q, "store": slug, "hits": hits,
                "context": context, "answer": answer}

    @app.get("/api/store/{slug}/raw")
    def store_raw(slug: str):
        """Original fetched documents (bronze layer): pre-chunk, and for
        video sources pre-verify — what the source actually said."""
        from ragpipeline.config import load_config
        base = Path(data_dir or load_config("config.yaml").data_dir)
        root = _safe_slug_root(slug, base)
        out = []
        if root is not None and (root / "bronze").is_dir():
            for p in sorted((root / "bronze").rglob("*")):
                if p.is_file():
                    text = p.read_text(encoding="utf-8", errors="replace")
                    out.append({"path": str(p.relative_to(root / "bronze")),
                                "chars": len(text), "text": text[:4000]})
        return {"slug": slug, "raw": out}

    @app.post("/api/trigger")
    def trigger(payload: dict):
        cmd = payload.get("cmd", "")
        params = payload.get("params") or {}
        spec = TRIGGER_PARAMS.get(cmd)
        if not spec:
            return {"started": False, "error": f"unknown cmd {cmd!r}"}
        argv = [cmd]
        for name in spec["positional"]:
            val = str(params.get(name, "")).strip()
            if not val:
                continue
            # youtube takes many URLs at once: split on whitespace/commas
            argv += val.replace(",", " ").split() if name == "urls" else [val]
        for name, flag in spec["flags"].items():
            val = params.get(name)
            if val in (None, ""):
                continue
            # boolean flags (--stt) take no value: 1/true/yes means on
            if str(val).strip().lower() in ("1", "true", "yes"):
                argv.append(flag)
            else:
                argv += [flag, str(val)]
        # Child process, not a thread: models (embedder, whisper) load in
        # the child and are reclaimed when it exits — a long-lived server
        # must not accumulate them run after run, and an OOM kills the
        # child instead of the UI. Events stream back as stdout JSON lines.
        import os
        import subprocess
        import sys

        env = {**os.environ, "RAGPIPELINE_EVENTS_STDOUT": "1",
               # a hung hub revision check must not freeze a run silently
               "HF_HUB_ETAG_TIMEOUT": "10"}
        proc = subprocess.Popen([sys.executable, "-m", "ragpipeline", *argv],
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", env=env)

        def pump(proc, cmd):
            for line in proc.stdout:
                line = line.strip()
                if line.startswith("{"):
                    try:
                        bus.publish(json.loads(line))
                    except Exception:
                        pass  # a stray brace line must not sink the run
            if proc.wait() != 0:
                bus.publish({"stage": "run", "state": "failed", "cmd": cmd})

        threading.Thread(target=pump, args=(proc, cmd), daemon=True).start()
        return {"started": True, "argv": argv}

    return app


def _source_quality(rows: list[dict]) -> dict:
    """Trust heuristic over one source's records — deliberately simple,
    with its components returned so a low score is explainable:
      55% mean classification score (is the content valuable?)
      25% share of non-thin chunks (text >= 200 chars)
      20% transcription reliability (exp(-fixes per record))
    """
    import math
    n = len(rows) or 1
    scores = [r["score"] for r in rows
              if isinstance(r.get("score"), (int, float))]
    avg_score = sum(scores) / len(scores) if scores else 0.5
    thin = sum(1 for r in rows if len(r.get("text") or "") < 200) / n
    fixes = sum(int(r.get("fixes_count") or 0) for r in rows)
    trust = (0.55 * avg_score + 0.25 * (1 - thin)
             + 0.20 * math.exp(-fixes / n))
    band = "high" if trust >= 0.75 else ("medium" if trust >= 0.5 else "low")
    return {"records": len(rows), "avg_score": round(avg_score, 2),
            "thin_frac": round(thin, 2), "fixes": fixes,
            "trust": round(trust * 100), "band": band}


def _sse(ev: dict) -> str:
    return f"data: {json.dumps(ev)}\n\n"


# (slug, row count, limit) -> entity graph; LLM calls are not free and
# the cache lives as long as the server process
_ENTITY_CACHE: dict = {}


def _first_store(data_dir):
    root = Path(data_dir)
    if not root.is_dir():
        return None
    for child in sorted(root.iterdir()):
        if (child / "gold" / "store.lance").exists():
            return child.name
    return None
