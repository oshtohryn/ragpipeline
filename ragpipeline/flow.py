"""Prefect flows: staged ingestion with medallion layout, checkpoints,
progress bars, and structured logging.

Layout per source (medallion):
    data/<slug>/
        bronze/            raw fetched content (HTML/JSON/text snapshots)
        silver/stages/     parse/figures/chunks/classifications checkpoints
        gold/figures/      extracted figure images
        gold/store.lance   enriched, embedded records (the RAG store)
        run.log            full structured log of the run
"""
import hashlib
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path

# This machine's SSL_CERT_FILE may point at a missing Anaconda cacert.pem,
# which breaks httpx (and therefore prefect) at import time. Fix before
# importing prefect.
_cert = os.environ.get("SSL_CERT_FILE", "")
if not (_cert and Path(_cert).exists()):
    try:
        import certifi
        os.environ["SSL_CERT_FILE"] = certifi.where()
    except ImportError:
        pass

from prefect import flow, get_run_logger, task

from ragpipeline.config import Config
from ragpipeline.events import emit
from ragpipeline.guardrails import validate_config, validate_document
from ragpipeline.llm import LLMClient
from ragpipeline.logging_setup import setup_logging
from ragpipeline.medallion import (
    ensure_layout,
    gold_figures_dir,
    gold_store_path,
    silver_stages_dir,
)
from ragpipeline.models import Chunk, Classification, Figure, Page
from ragpipeline.stages.chunk import (
    chunk_document,
    chunk_pages,
    chunk_transcript,
    small_to_big,
)
from ragpipeline.stages.classify import classify_and_rank
from ragpipeline.stages.figures import extract_figures
from ragpipeline.stages.parse import parse_pdf
from ragpipeline.store import build_embedder, store_records
from ragpipeline.utils import slugify

logger = logging.getLogger("ragpipeline")


def save_stage(root: Path, name: str, data) -> None:
    d = silver_stages_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8")


def load_stage(root: Path, name: str):
    p = silver_stages_dir(root) / f"{name}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("corrupt stage checkpoint %s: %s — will re-run stage",
                       p, e)
        return None


def _docs_fingerprint(documents) -> list[str]:
    """Order-independent fingerprint of the input document set.

    One hash per document over (doc_id, url, text); sorted so a crawl
    that returns the same pages in a different order still cache-hits.
    Any new/changed/removed document changes the fingerprint and
    invalidates the chunks checkpoint — re-ingesting a source whose
    fetch grew no longer silently drops the additions.
    """
    return sorted(
        hashlib.sha256(f"{d.doc_id}|{d.url or ''}|{d.text}".encode()
).hexdigest() for d in documents)


def _chunks_fingerprint(chunks) -> list[str]:
    """Fingerprint of the chunk set a classifications checkpoint belongs
    to — re-chunking invalidates stale classifications instead of
    pairing them with the wrong text by position."""
    return sorted(
        hashlib.sha256(f"{c.chunk_id}|{c.text}".encode()).hexdigest()
        for c in chunks)


def _file_fingerprint(path: Path) -> str:
    """Streaming SHA-256 of a file (books: detect content replaced at
    the same path/slug between runs)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _reconstruct(cls, data):
    """Rebuild a dataclass from checkpoint JSON, ignoring keys the class
    no longer declares — adding/removing fields never breaks resume on
    checkpoints written by older versions."""
    fields = cls.__dataclass_fields__
    return cls(**{k: v for k, v in data.items() if k in fields})


def _llm_metrics(client) -> dict:
    """Cumulative LLM call stats for the run (empty when no calls were
    made, e.g. a fully cached classify stage)."""
    getter = getattr(client, "stats_summary", None)
    return getter() if callable(getter) else {}


def _embed_metrics(embedder, n: int) -> dict:
    """Embedding throughput for the just-finished store_records call."""
    st = getattr(embedder, "last_stats", None) or {}
    secs = st.get("secs") or 0.0
    texts = st.get("texts") or n
    return {"emb_s": secs, "vecps": round(texts / secs) if secs > 0 else 0}


@flow(name="book-ingest")
def run_ingest(pdf_path: Path, config: Config, data_dir: Path,
               client=None, embedder=None) -> None:
    """Ingest a book PDF end-to-end, resuming from stage checkpoints."""
    validate_config(config)
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"pdf not found: {pdf_path}")
    book = slugify(pdf_path.stem)
    root = ensure_layout(Path(data_dir) / book)
    setup_logging(root / "run.log")
    run_logger = get_run_logger()
    logger.info("=== book-ingest start: %s -> %s", pdf_path, root)

    # source fingerprint: a PDF replaced at the same path (same slug)
    # must not resume from checkpoints of the old content. Legacy stores
    # without a fingerprint are trusted (slug encodes the filename; the
    # fingerprint is recorded now so future runs can verify).
    src_fp = _file_fingerprint(pdf_path)
    saved_fp = load_stage(root, "sourcefp")
    stale_wipe = saved_fp is not None and saved_fp != src_fp
    if stale_wipe:
        logger.warning("[ingest] %s changed since last run — discarding "
                       "stale stage checkpoints", pdf_path.name)
        for name in ("parse", "figures", "chunks", "classifications",
                     "done", "sourcefp"):
            (silver_stages_dir(root) / f"{name}.json").unlink(missing_ok=True)
    elif saved_fp is None:
        logger.info("[ingest] no source fingerprint on file (legacy "
                    "store) — trusting existing checkpoints")
    save_stage(root, "sourcefp", src_fp)

    if client is None:
        client = LLMClient(config)
    if embedder is None:
        embedder = build_embedder(config.embed_model, config.embed_url,
                                  config.embed_dim, config.embed_batch_size)

    from rich.progress import Progress
    with Progress() as progress:
        parse_bar = progress.add_task("parse", total=None)
        fig_bar = progress.add_task("figures", total=None)
        chunk_bar = progress.add_task("chunks", total=None)
        cls_bar = progress.add_task("classify", total=None)

        def track(bar, stage):
            """Rich bar update plus a bus event so the UI shows %/ETA."""
            def cb(step, total):
                progress.update(bar, total=total, completed=step)
                emit(stage, "progress", done=step, total=total)
            return cb

        @task(name="parse")
        def t_parse():
            cached = load_stage(root, "parse")
            if cached is not None:
                emit("parse", "done", cached=True)
                logger.info("[parse] checkpoint found, skipping")
                return [_reconstruct(Page, c) for c in cached]
            emit("parse", "running", source=pdf_path.name)
            logger.info("[parse] extracting text from %s", pdf_path.name)
            pages = parse_pdf(pdf_path, progress=track(parse_bar, "parse"))
            save_stage(root, "parse", [asdict(p) for p in pages])
            emit("parse", "done", pages=len(pages))
            logger.info("[parse] done: %d pages", len(pages))
            return pages

        @task(name="figures")
        def t_figures(pages):
            cached = load_stage(root, "figures")
            if cached is not None:
                emit("figures", "done", cached=True)
                logger.info("[figures] checkpoint found, skipping")
                return [_reconstruct(Figure, c) for c in cached]
            emit("figures", "running")
            logger.info("[figures] extracting figures")
            figs = extract_figures(
                pdf_path, book, gold_figures_dir(root), pages,
                progress=track(fig_bar, "figures"))
            save_stage(root, "figures", [asdict(f) for f in figs])
            emit("figures", "done", figures=len(figs))
            logger.info("[figures] done: %d figures", len(figs))
            return figs

        @task(name="chunks")
        def t_chunks(pages):
            cached = load_stage(root, "chunks")
            if cached is not None:
                emit("chunk", "done", cached=True)
                logger.info("[chunks] checkpoint found, skipping")
                return [_reconstruct(Chunk, c) for c in cached]
            emit("chunk", "running")
            chunks = small_to_big(chunk_pages(pages, book), book)
            progress.update(chunk_bar, total=len(chunks), completed=len(chunks))
            save_stage(root, "chunks", [asdict(c) for c in chunks])
            emit("chunk", "done", chunks=len(chunks))
            logger.info("[chunks] done: %d chunks", len(chunks))
            return chunks

        @task(name="classify")
        def t_classify(chunks, figures):
            chunks_fp = _chunks_fingerprint(chunks)
            cached = load_stage(root, "classifications")
            saved_fp = load_stage(root, "chunksfp")
            if cached is not None and saved_fp == chunks_fp:
                emit("classify", "done", cached=True)
                logger.info("[classify] checkpoint found, skipping")
                return [_reconstruct(Classification, c) for c in cached]
            if cached is not None:
                logger.warning("[classify] chunks changed since "
                               "checkpoint — re-classifying")
            emit("classify", "running", chunks=len(chunks))
            logger.info("[classify] classifying %d chunks via %s",
                        len(chunks), config.llm_url)
            cls = classify_and_rank(
                chunks, figures, client, workers=4,
                batch_size=config.classify_batch_size,
                progress=track(cls_bar, "classify"))
            save_stage(root, "classifications", [asdict(c) for c in cls])
            save_stage(root, "chunksfp", chunks_fp)
            emit("classify", "done", classified=len(cls), **_llm_metrics(client))
            logger.info("[classify] done: %d classifications", len(cls))
            return cls

        @task(name="store")
        def t_store(chunks, cls, figures):
            db = gold_store_path(root)
            emit("embed", "running")
            logger.info("[store] embedding + writing %s", db)
            # replaced PDF content must not merge with rows of the old
            # content; an unchanged source keeps merge-by-chunk_id so a
            # partially failed run can't shrink the store
            store_records(chunks, cls, embedder, db, figures=figures,
                          merge=not stale_wipe)
            emit("embed", "done", vectors=len(chunks), **_embed_metrics(embedder, len(chunks)))
            emit("store", "done", records=len(chunks))
            save_stage(root, "done", {"chunks": len(chunks),
                                      "figures": len(figures)})
            logger.info("[store] done: %d chunks, %d figures",
                        len(chunks), len(figures))

        pages = t_parse()
        figures = t_figures(pages)
        chunks = t_chunks(pages)
        cls = t_classify(chunks, figures)
        t_store(chunks, cls, figures)

    logger.info("=== book-ingest done: %s", root)
    run_logger.info("ingest complete: %s", root)


@flow(name="source-ingest")
def run_source(documents, config: Config, data_dir: Path, slug: str,
               client=None, embedder=None, quality: bool = True) -> None:
    """Ingest fetched Documents (web/text) into one source store.

    Same staging/checkpointing as run_ingest, minus parse/figure extraction
    (fetchers already produced text); chunks carry source metadata.
    """
    validate_config(config)
    data_dir = Path(data_dir)
    root = ensure_layout(data_dir / slug)
    setup_logging(root / "run.log")
    run_logger = get_run_logger()
    documents = list(documents)
    for doc in documents:
        validate_document(doc)
    if quality:
        from ragpipeline.quality import filter_documents
        documents, drops = filter_documents(
            documents, config.min_chars, config.languages)
        for doc_id, reason in drops:
            logger.info("[quality] dropped %s: %s", doc_id, reason)
        emit("quality", "done", kept=len(documents), dropped=len(drops))
        logger.info("[quality] kept %d dropped %d", len(documents),
                    len(drops))
    else:
        logger.info("[quality] filter disabled for this source")
    logger.info("=== source-ingest start: %d documents -> %s",
                len(documents), root)

    if client is None:
        client = LLMClient(config)
    if embedder is None:
        embedder = build_embedder(config.embed_model, config.embed_url,
                                  config.embed_dim, config.embed_batch_size)

    from rich.progress import Progress
    with Progress() as progress:
        chunk_bar = progress.add_task("chunks", total=None)
        cls_bar = progress.add_task("classify", total=None)

        def track(bar, stage):
            """Rich bar update plus a bus event so the UI shows %/ETA."""
            def cb(step, total):
                progress.update(bar, total=total, completed=step)
                emit(stage, "progress", done=step, total=total)
            return cb

        @task(name="chunks")
        def t_chunks():
            docs_fp = _docs_fingerprint(documents)
            cached = load_stage(root, "chunks")
            saved_fp = load_stage(root, "docsfp")
            if cached is not None and saved_fp == docs_fp:
                emit("chunk", "done", cached=True)
                logger.info("[chunks] checkpoint found, skipping")
                # _meta is bookkeeping stored alongside chunks; strip it
                # before reconstructing Chunk objects
                meta_by_chunk = {c["chunk_id"]: c.pop("_meta", None)
                                 for c in cached}
                return ([_reconstruct(Chunk, c) for c in cached],
                        meta_by_chunk)
            if cached is not None:
                logger.warning("[chunks] document set changed since "
                               "checkpoint (%d docs now, %d fingerprinted)"
                               " — re-chunking",
                               len(documents), len(saved_fp or []))
            emit("chunk", "running")
            # chunk each document separately so every chunk maps to its
            # source document exactly; renumber chunk_ids globally
            chunks = []
            meta_by_chunk = {}
            n = 0
            for doc in documents:
                # transcript docs window on [mm:ss] timestamps; everything
                # else gets structure-aware markdown chunking
                if getattr(doc, "chunk_hint", "auto") == "transcript":
                    doc_chunks = chunk_transcript(doc, slug)
                else:
                    doc_chunks = small_to_big(
                        chunk_document(doc, slug), slug)
                for c in doc_chunks:
                    c.chunk_id = f"{slug}-c{n:05d}"
                    n += 1
                    chunks.append(c)
                    meta_by_chunk[c.chunk_id] = {
                        "source": doc.source,
                        "source_url": doc.url,
                        "collected_at": doc.collected_at,
                        "title": doc.title,
                        "author": doc.author,
                        "posted_at": doc.posted_at,
                        "tags": list(doc.tags),
                        "thread_id": doc.thread_id,
                        "parent_id": doc.parent_id,
                        "fixes_count": getattr(doc, "fixes_count", 0),
                        "language": doc.language,
                    }
            progress.update(chunk_bar, total=len(chunks),
                            completed=len(chunks))
            save_stage(root, "chunks",
                       [asdict(c) | {"_meta": meta_by_chunk[c.chunk_id]}
                        for c in chunks])
            save_stage(root, "docsfp", docs_fp)
            emit("chunk", "done", chunks=len(chunks))
            logger.info("[chunks] done: %d chunks from %d documents",
                        len(chunks), len(documents))
            return chunks, meta_by_chunk

        @task(name="classify")
        def t_classify(chunks):
            chunks_fp = _chunks_fingerprint(chunks)
            cached = load_stage(root, "classifications")
            saved_fp = load_stage(root, "chunksfp")
            if cached is not None and saved_fp == chunks_fp:
                emit("classify", "done", cached=True)
                logger.info("[classify] checkpoint found, skipping")
                return [_reconstruct(Classification, c) for c in cached]
            if cached is not None:
                logger.warning("[classify] chunks changed since "
                               "checkpoint — re-classifying")
            # web/text sources carry no figures; only the PDF path
            # extracts them (stages/figures.py)
            figures: list[Figure] = []
            emit("classify", "running", chunks=len(chunks))
            logger.info("[classify] classifying %d chunks", len(chunks))
            cls = classify_and_rank(
                chunks, figures, client, workers=4,
                batch_size=config.classify_batch_size,
                progress=track(cls_bar, "classify"))
            save_stage(root, "classifications", [asdict(c) for c in cls])
            save_stage(root, "chunksfp", chunks_fp)
            emit("classify", "done", classified=len(cls), **_llm_metrics(client))
            logger.info("[classify] done: %d classifications", len(cls))
            return cls

        @task(name="store")
        def t_store(chunks, cls, meta_by_chunk):
            db = gold_store_path(root)
            emit("embed", "running")
            logger.info("[store] embedding + writing %s", db)
            # refetched documents replace their old rows wholesale: a web
            # source that shrank must not leave stale chunks behind, while
            # documents this run didn't fetch keep their rows (merge)
            replace_urls = {doc.url for doc in documents
                            if getattr(doc, "url", None)}
            store_records(chunks, cls, embedder, db,
                          meta_by_chunk=meta_by_chunk,
                          near_threshold=config.dedup_near_threshold,
                          replace_sources=replace_urls or None)
            emit("embed", "done", vectors=len(chunks), **_embed_metrics(embedder, len(chunks)))
            emit("store", "done", records=len(chunks))
            save_stage(root, "done", {"chunks": len(chunks),
                                      "documents": len(documents)})
            logger.info("[store] done: %d chunks from %d documents",
                        len(chunks), len(documents))

        chunks, meta_by_chunk = t_chunks()
        cls = t_classify(chunks)
        t_store(chunks, cls, meta_by_chunk)

    logger.info("=== source-ingest done: %s", root)
    run_logger.info("ingest complete: %s", root)
