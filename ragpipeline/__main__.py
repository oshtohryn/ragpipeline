"""CLI: python -m ragpipeline ingest|search|ingest-url|crawl|...

Every command:
- validates inputs up front (guardrails) — bad input fails fast with a
  clear message, not a deep traceback
- logs to <source>/run.log and console
- shows progress (rich bars in flows, tqdm in fetch loops)
"""
import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

from ragpipeline.config import load_config
from ragpipeline.events import emit
from ragpipeline.guardrails import GuardrailError, validate_url
from ragpipeline.logging_setup import setup_logging
from ragpipeline.medallion import ensure_layout
from ragpipeline.store import (
    build_embedder,
    expand_context,
    format_context,
    search,
    search_hybrid,
)
from ragpipeline.utils import slugify

logger = setup_logging(Path("ragpipeline.log"), max_bytes=5_000_000)


def _source_slug(url: str) -> str:
    """Host + path slug. Host-only would collide: five Wikipedia
    articles share one host and would all write to the same store,
    reusing each other's stage checkpoints."""
    p = urlparse(url)
    host = (p.netloc or "local").replace("www.", "").replace(".", "-")
    path = slugify(p.path.replace("/", "-"))
    return f"{host}-{path}" if path else host


def _find_stores(data_dir: Path):
    """Gold stores, plus legacy flat stores from older layouts."""
    stores = sorted(data_dir.glob("*/gold/store.lance"))
    legacy = sorted(data_dir.glob("*/store.lance"))
    return stores + [s for s in legacy if s not in stores]


def cmd_ingest(args):
    from ragpipeline.flow import run_ingest
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model, cfg.embed_url, cfg.embed_dim,
                   cfg.embed_batch_size)
    run_ingest(Path(args.pdf), cfg, Path(cfg.data_dir), embedder=embedder)


def cmd_ingest_url(args):
    from ragpipeline.fetchers.url import fetch_url
    from ragpipeline.flow import run_source
    cfg = load_config(args.config)
    url = validate_url(args.url)
    embedder = build_embedder(cfg.embed_model, cfg.embed_url, cfg.embed_dim,
                   cfg.embed_batch_size)
    slug = _source_slug(url)
    root = ensure_layout(Path(cfg.data_dir) / slug)
    emit("fetch", "running", kind="url", url=url)
    doc = fetch_url(url, source=slug, bronze_root=root)
    emit("fetch", "done", chars=len(doc.text))
    validate_document_guard(doc)
    run_source([doc], cfg, Path(cfg.data_dir), slug, embedder=embedder)


def validate_document_guard(doc):
    from ragpipeline.guardrails import validate_document
    validate_document(doc)


def cmd_crawl(args):
    from ragpipeline.fetchers.sitemap import crawl_site
    from ragpipeline.flow import run_source
    cfg = load_config(args.config)
    url = validate_url(args.url)
    embedder = build_embedder(cfg.embed_model, cfg.embed_url, cfg.embed_dim,
                   cfg.embed_batch_size)
    slug = _source_slug(url)
    root = ensure_layout(Path(cfg.data_dir) / slug)
    emit("fetch", "running", kind="crawl", url=url,
         max_pages=args.max_pages)
    docs = crawl_site(url, source=slug, max_pages=args.max_pages,
                      delay=args.delay, bronze_root=root)
    emit("fetch", "done", docs=len(docs))
    if not docs:
        logger.warning("crawl fetched no pages from %s", url)
        print("no pages fetched")
        return False
    run_source(docs, cfg, Path(cfg.data_dir), slug, embedder=embedder)
    return True


def cmd_ingest_stackexchange(args):
    from ragpipeline.fetchers.stackexchange import (
        fetch_stackexchange,
        se_slug,
    )
    from ragpipeline.flow import run_source
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model, cfg.embed_url, cfg.embed_dim,
                   cfg.embed_batch_size)
    slug = se_slug(args.site, args.tagged)
    root = ensure_layout(Path(cfg.data_dir) / slug)
    emit("fetch", "running", kind="stackexchange", site=args.site,
         tagged=args.tagged)
    docs = fetch_stackexchange(
        args.site, args.tagged,
        max_questions=args.max, min_score=args.min_score,
        min_answer_score=args.min_answer_score, delay=args.delay,
        bronze_root=root, api_key=cfg.se_api_key)
    emit("fetch", "done", docs=len(docs))
    if not docs:
        logger.warning("stackexchange fetch returned no questions "
                       "for %s tagged %s", args.site, args.tagged)
        print("no questions fetched")
        return False
    run_source(docs, cfg, Path(cfg.data_dir), slug, embedder=embedder)
    return True


def cmd_ingest_youtube(args):
    import re as _re

    from ragpipeline.fetchers.youtube import fetch_youtube
    from ragpipeline.flow import run_source
    from ragpipeline.utils import slugify
    if not args.urls and not args.channel:
        raise GuardrailError("ingest-youtube needs at least one URL "
                             "or --channel")
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model, cfg.embed_url, cfg.embed_dim,
                   cfg.embed_batch_size)
    if args.channel:
        slug = f"yt-{slugify(args.channel.lstrip('@'))}"
    else:
        first = args.urls[0].strip()
        m = _re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", first)
        if m:
            slug = f"yt-{m.group(1)}"
        elif first.startswith("@"):
            # handle URL ("@W2AEW"): slug from the handle, not the raw
            # URL, so the store directory is human-meaningful
            slug = f"yt-{slugify(first.lstrip('@'))}"
        else:
            slug = f"yt-{slugify(first)}"
    root = ensure_layout(Path(cfg.data_dir) / slug)
    stt_model = cfg.whisper_model if getattr(args, "stt", False) else None
    emit("fetch", "running",
         kind="youtube audio+stt" if stt_model else "youtube transcripts",
         targets=(args.urls or []) + ([args.channel] if args.channel else []))
    # fetch/stt done events come from the fetcher itself, per video and in
    # order: download finishes (fetch done) before whisper starts (stt)
    docs = fetch_youtube(targets=args.urls, channel=args.channel,
                         max_videos=args.max_videos, bronze_root=root,
                         source=slug, stt_model=stt_model)
    if not docs:
        logger.warning("youtube fetch returned no transcripts")
        print("no transcripts fetched")
        return False
    if stt_model:
        from ragpipeline.llm import LLMClient
        _verify_docs(docs, LLMClient(cfg))
    run_source(docs, cfg, Path(cfg.data_dir), slug, embedder=embedder)
    return True


def _verify_docs(docs, client) -> int:
    """LLM proofread pass per document; returns total corrections."""
    from ragpipeline.stages.verify import verify_transcript
    total = 0
    for doc in docs:
        emit("verify", "running")
        text, fixes = verify_transcript(doc.text, client)
        emit("verify", "done", fixes=fixes)
        doc.text = text
        doc.fixes_count = fixes
        total += fixes
    return total


VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov")


def cmd_ingest_video(args):
    """Ingest local video files (folder or single file) as sources.

    Speech-to-text runs first, then the transcript is proofread by the
    local LLM (verify pass); the verified text flows through run_source
    like every other fetched source.
    """
    from ragpipeline.fetchers.video import fetch_video
    from ragpipeline.flow import run_source
    from ragpipeline.llm import LLMClient
    from ragpipeline.utils import slugify
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model, cfg.embed_url, cfg.embed_dim,
                              cfg.embed_batch_size)
    client = LLMClient(cfg)
    root_path = Path(args.path)
    if root_path.is_dir():
        videos = sorted(p for ext in VIDEO_EXTS
                        for p in root_path.glob(f"*{ext}"))
    else:
        videos = [root_path]
    model = args.whisper_model or cfg.whisper_model
    fetched: list[tuple[str, object]] = []
    for v in videos:
        slug = f"vid-{slugify(v.stem)}"
        emit("fetch", "running", kind="video+stt", file=v.name,
             model=model)
        # local file: the load is instant; whisper then transcribes and
        # emits its own stt running/done inside fetch_video
        emit("fetch", "done", file=v.name)
        doc = fetch_video(v, slug, model=model)
        # bronze keeps the raw whisper output: pre-verify original text
        from ragpipeline.medallion import bronze_path
        bronze_path(ensure_layout(Path(cfg.data_dir) / slug),
                    "transcripts", v.stem,
                    json.dumps({"file": v.name, "model": model,
                                "text": doc.text}, ensure_ascii=False))
        fetched.append((slug, doc))
    _verify_docs([d for _, d in fetched], client)
    for slug, doc in fetched:
        if not doc.text.strip():
            logger.warning("no speech in %s", slug)
            print(f"{slug}: empty transcript, skipped")
            continue
        run_source([doc], cfg, Path(cfg.data_dir), slug,
                   embedder=embedder)


def cmd_ui(args):
    """Serve the process-visibility UI: live DAG, logs, analytics, trigger."""
    import logging

    from ragpipeline.events import BusLogHandler, bus
    from ragpipeline.server import create_app
    # setup_logging sets propagate=False on the pipeline logger, so a root
    # handler would see nothing: attach the mirror where records live.
    for name in ("ragpipeline", "prefect"):
        lg = logging.getLogger(name)
        if not any(isinstance(h, BusLogHandler) for h in lg.handlers):
            lg.addHandler(BusLogHandler(bus))
    import uvicorn
    print(f"process UI on http://127.0.0.1:{args.port}")
    try:
        uvicorn.run(create_app(), host="127.0.0.1", port=args.port,
                    log_level="warning")
    except OSError as exc:   # e.g. another ui already holds the port
        print(f"port {args.port} in use — another `ragpipeline ui` is "
              f"running; pass --port N or stop it first. ({exc})")


def cmd_ingest_file(args):
    from ragpipeline.fetchers.url import fetch_file
    from ragpipeline.flow import run_source
    from ragpipeline.utils import slugify
    path = Path(args.path)
    if not path.exists():
        raise GuardrailError(f"file not found: {path}")
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model, cfg.embed_url, cfg.embed_dim,
                   cfg.embed_batch_size)
    slug = slugify(path.stem)
    emit("fetch", "running", kind="file", file=path.name)
    doc = fetch_file(path)
    emit("fetch", "done", chars=len(doc.text))
    validate_document_guard(doc)
    # user files are exempt from web quality filters — a short personal
    # note is the whole point of the store, not noise to drop
    run_source([doc], cfg, Path(cfg.data_dir), slug, embedder=embedder,
               quality=False)


def cmd_collect(args):
    """Run every source in a topic manifest; one bad source must not
    sink the rest."""
    from ragpipeline.topics import build_args, load_topic
    cfg = load_config(args.config)
    build_embedder(cfg.embed_model, cfg.embed_url, cfg.embed_dim,
                   cfg.embed_batch_size).warm()  # load/warm once up front
    topic = load_topic(args.manifest)
    dispatch = {
        "url": cmd_ingest_url,
        "crawl": cmd_crawl,
        "file": cmd_ingest_file,
        "stackexchange": cmd_ingest_stackexchange,
        "youtube": cmd_ingest_youtube,
        "video": cmd_ingest_video,
        "book": cmd_ingest,
    }
    ok = failed = matched = 0
    for i, spec in enumerate(topic.sources):
        if args.only and spec.type != args.only:
            continue
        matched += 1
        label = f"source {i} ({spec.type})"
        logger.info("=== topic %s: %s", topic.name, label)
        try:
            result = dispatch[spec.type](build_args(spec, args.config))
            if result is False:
                # the source fetched zero documents: an "ok" here would
                # hide a dead fetcher (e.g. a site that 403s)
                failed += 1
                logger.warning("topic: %s fetched no documents", label)
                print(f"[collect] {label}: failed: no documents fetched")
            else:
                ok += 1
                print(f"[collect] {label}: ok")
        except Exception as exc:
            failed += 1
            logger.warning("topic: %s failed: %s", label, exc)
            print(f"[collect] {label}: failed: {exc}")
    print(f"[collect] topic {topic.name}: {ok} ok, {failed} failed")
    if failed:
        sys.exit(1)
    if args.only and not matched:
        print(f"[collect] no sources of type {args.only} in manifest")
        sys.exit(1)


def _rerank_records(cfg, query, hits):
    """Normalize (distance, Record)/Record hits to records, reordered by
    the cross-encoder when rerank_model is configured."""
    records = [item[1] if isinstance(item, tuple) else item for item in hits]
    if cfg.rerank_model and records:
        from ragpipeline.store import build_reranker, rerank
        records = rerank(query, records, build_reranker(cfg.rerank_model))
    return records


def cmd_search(args):
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model, cfg.embed_url, cfg.embed_dim,
                   cfg.embed_batch_size)
    data_dir = Path(cfg.data_dir)
    # reranking needs a wider candidate pool than the final k
    pool = args.k * 3 if cfg.rerank_model else args.k
    filters = {}
    if args.kind:
        filters["kind"] = args.kind
    if args.source:
        filters["source"] = args.source
    hybrid = args.hybrid if args.hybrid is not None else cfg.search_hybrid
    expand_n = (args.expand if args.expand is not None
                else cfg.expand_context)

    if args.all:
        stores = _find_stores(data_dir)
        if not stores:
            print("no stores found under", data_dir)
            return
        if hybrid:
            # hybrid relevance scores are not comparable across stores;
            # --all keeps distance-ranked vector search
            print("note: --hybrid applies to single-store search; "
                  "--all uses vector search")
        hits = []
        for db in stores:
            try:
                store_hits = search(db, embedder, args.query, k=pool,
                                    with_distance=True,
                                    filters=filters or None)
                if expand_n > 0:
                    # small-to-big: expand inside the owning store, before
                    # cross-store ranking (records carry no db path)
                    expand_context(db, [r for _, r in store_hits], expand_n)
                hits.extend(store_hits)
            except Exception as e:  # one corrupt store must not kill search
                logger.warning("skipping store %s: %s", db, e)
        # rank across stores by vector distance (lower = more relevant);
        # classification score is metadata, not query relevance
        hits.sort(key=lambda dr: dr[0] if dr[0] is not None else 9e9)
        # cross-store dedup: identical text (e.g. one article crawled
        # into two stores) is shown once — best distance wins
        from ragpipeline.quality import content_hash
        seen: set[str] = set()
        deduped = []
        for d, r in hits:
            h = content_hash(r.text)
            if h in seen:
                continue
            seen.add(h)
            deduped.append((d, r))
        hits = deduped[:pool]
    else:
        db = data_dir / args.book / "gold" / "store.lance"
        if not db.exists():
            # legacy layout fallback
            db = data_dir / args.book / "store.lance"
        if hybrid:
            hits = search_hybrid(db, embedder, args.query, k=pool,
                                 filters=filters or None)
        else:
            hits = search(db, embedder, args.query, k=pool,
                          filters=filters or None)

    if not hits:
        print("no results")
        return
    records = _rerank_records(cfg, args.query, hits)[: args.k]
    if expand_n > 0 and not args.all:
        # small-to-big: retrieval matches small chunks; the consumer model
        # reads continuity around each hit
        records = expand_context(db, records, expand_n)
    if args.format_context:
        print(format_context(records))
        return
    for h in records:
        fig = f" [fig:{h.figure_id}]" if h.figure_id else ""
        src = f" ({h.source})" if h.source else ""
        when = f" @{h.collected_at}" if h.collected_at else ""
        print(f"- [{h.kind} {h.score:.2f}] p{h.page_start}-{h.page_end}"
              f"{fig}{src}{when}")
        attr = " — ".join(x for x in (h.title, h.author, h.posted_at) if x)
        if attr:
            print(f"  {attr}")
        print(f"  {h.summary}")
        if h.source_url:
            print(f"  {h.source_url}")


def main(argv=None):
    import os

    from ragpipeline import events as _events
    if os.environ.get("RAGPIPELINE_EVENTS_STDOUT") == "1":
        # running as a child of the UI server: events go back over stdout,
        # and log records mirror into the bus so the UI log pane sees them
        _events.STDOUT_MODE = True
        import logging

        from ragpipeline.events import BusLogHandler
        from ragpipeline.events import bus as _bus
        for name in ("ragpipeline", "prefect"):
            lg = logging.getLogger(name)
            if not any(isinstance(h, BusLogHandler) for h in lg.handlers):
                lg.addHandler(BusLogHandler(_bus))
    # Windows consoles default to cp1252; summaries/text can contain
    # any unicode (Ω, –, emoji) — print as UTF-8 everywhere.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(prog="ragpipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest", help="ingest a book PDF")
    pi.add_argument("pdf")
    pi.add_argument("--config", default="config.yaml")
    pi.set_defaults(func=cmd_ingest)

    pu = sub.add_parser("ingest-url", help="ingest a single web page")
    pu.add_argument("url")
    pu.add_argument("--config", default="config.yaml")
    pu.set_defaults(func=cmd_ingest_url)

    pc = sub.add_parser("crawl", help="bounded crawl of a site")
    pc.add_argument("url")
    pc.add_argument("--config", default="config.yaml")
    pc.add_argument("--max-pages", type=int, default=50)
    pc.add_argument("--delay", type=float, default=1.5)
    pc.set_defaults(func=cmd_crawl)

    px = sub.add_parser("ingest-stackexchange",
                        help="ingest Stack Exchange questions by tag")
    px.add_argument("--site", required=True,
                    help="e.g. electronics.stackexchange.com")
    px.add_argument("--tagged", required=True, help="tag name")
    px.add_argument("--max", type=int, default=50, dest="max",
                    help="max questions (default 50)")
    px.add_argument("--min-score", type=int, default=0, dest="min_score")
    px.add_argument("--min-answer-score", type=int, default=0,
                    dest="min_answer_score")
    px.add_argument("--delay", type=float, default=1.0,
                    help="seconds between API requests (default 1.0)")
    px.add_argument("--config", default="config.yaml")
    px.set_defaults(func=cmd_ingest_stackexchange)

    pt = sub.add_parser("collect", help="run a topic manifest")
    pt.add_argument("manifest", help="topics/<name>.yaml")
    pt.add_argument("--config", default="config.yaml")
    pt.add_argument("--only", help="run only sources of this type")
    pt.set_defaults(func=cmd_collect)

    py = sub.add_parser("ingest-youtube", help="ingest YouTube transcripts")
    py.add_argument("urls", nargs="*", help="video URLs")
    py.add_argument("--channel", help="channel handle, e.g. @w2ae")
    py.add_argument("--max-videos", type=int, default=10,
                    dest="max_videos")
    py.add_argument("--stt", action="store_true",
                    help="download audio and transcribe with whisper "
                         "instead of reading captions")
    py.add_argument("--config", default="config.yaml")
    py.set_defaults(func=cmd_ingest_youtube)

    pv = sub.add_parser("ingest-video",
                        help="ingest local videos via speech-to-text")
    pv.add_argument("--path", required=True,
                    help="video file or folder of videos")
    pv.add_argument("--whisper-model", default="", dest="whisper_model",
                    help="override config whisper_model (default large-v3)")
    pv.add_argument("--config", default="config.yaml")
    pv.set_defaults(func=cmd_ingest_video)

    pf = sub.add_parser("ingest-file", help="ingest a local .txt/.md/.html")
    pf.add_argument("path")
    pf.add_argument("--config", default="config.yaml")
    pf.set_defaults(func=cmd_ingest_file)

    pu2 = sub.add_parser("ui", help="serve the process-visibility UI")
    pu2.add_argument("--port", type=int, default=8400)
    pu2.set_defaults(func=cmd_ui)

    ps = sub.add_parser("search", help="search ingested knowledge")
    ps.add_argument("query")
    ps.add_argument("--config", default="config.yaml")
    ps.add_argument("--book", help="book/source slug under data_dir")
    ps.add_argument("--all", action="store_true",
                    help="search every store under data_dir")
    ps.add_argument("--k", type=int, default=8)
    ps.add_argument("--hybrid", action="store_true", default=None,
                    help="vector+full-text hybrid search (single store; "
                         "overrides search_hybrid in config)")
    ps.add_argument("--kind", action="append",
                    help="filter by classification kind (repeatable)")
    ps.add_argument("--source", action="append",
                    help="filter by source slug (repeatable)")
    ps.add_argument("--format-context", action="store_true",
                    dest="format_context",
                    help="print delimited injection-hygiene context")
    ps.add_argument("--expand", type=int, default=None,
                    help="small-to-big: surround each hit with N neighbouring "
                         "chunks from the same source (overrides "
                         "expand_context in config)")
    ps.set_defaults(func=cmd_search)

    args = p.parse_args(argv)
    if args.cmd == "search" and not args.all and not args.book:
        p.error("search requires --book <slug> or --all")

    try:
        emit("run", "start", cmd=args.cmd,
             params={k: v for k, v in vars(args).items()
                     if v not in (None, "", False)
                     and k not in ("func", "config")})
        result = args.func(args)
        emit("run", "done" if result is not False else "failed",
             cmd=args.cmd)
    except GuardrailError as e:
        logger.error("guardrail: %s", e)
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
    except (FileNotFoundError, RuntimeError) as e:
        # fetch/store failures: logged, clean message, no traceback
        logger.error("%s", e)
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning("interrupted by user")
        print("interrupted", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        # last resort: log full traceback for diagnosis, clean message out
        logger.exception("unexpected error: %s", e)
        print(f"unexpected error (see run.log): {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
