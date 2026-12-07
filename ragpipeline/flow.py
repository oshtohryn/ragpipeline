"""Prefect flow: staged ingestion with checkpoints, progress bars, logs."""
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
from ragpipeline.llm import LLMClient
from ragpipeline.models import Chunk, Classification, Figure, Page
from ragpipeline.store import Embedder, store_records
from ragpipeline.stages.chunk import chunk_pages
from ragpipeline.stages.classify import classify_and_rank
from ragpipeline.stages.figures import extract_figures
from ragpipeline.stages.parse import parse_pdf
from ragpipeline.utils import book_dir, slugify

STAGES = ("parse", "figures", "chunks", "classifications")


def save_stage(bdir: Path, name: str, data) -> None:
    (bdir / "stages" / f"{name}.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8")


def load_stage(bdir: Path, name: str):
    p = bdir / "stages" / f"{name}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _setup_logging(bdir: Path):
    logger = logging.getLogger("ragpipeline")
    if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
        h = logging.FileHandler(bdir / "run.log", encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)


@flow(name="book-ingest")
def run_ingest(pdf_path: Path, config: Config, data_dir: Path,
               client=None, embedder=None) -> None:
    """Ingest a book PDF end-to-end, resuming from stage checkpoints."""
    pdf_path = Path(pdf_path)
    book = slugify(pdf_path.stem)
    bdir = book_dir(data_dir, book)
    _setup_logging(bdir)
    logger = get_run_logger()
    logger.info("ingesting %s into %s", pdf_path, bdir)

    if client is None:
        client = LLMClient(config)
    if embedder is None:
        embedder = Embedder(config.embed_model)

    from rich.progress import Progress
    with Progress() as progress:
        parse_bar = progress.add_task("parse", total=None)
        fig_bar = progress.add_task("figures", total=None)
        chunk_bar = progress.add_task("chunks", total=None)
        cls_bar = progress.add_task("classify", total=None)

        @task(name="parse")
        def t_parse():
            cached = load_stage(bdir, "parse")
            if cached is not None:
                logger.info("resuming, skipping parse")
                return [Page(**c) for c in cached]
            pages = parse_pdf(
                pdf_path,
                progress=lambda step, total: progress.update(
                    parse_bar, total=total, completed=step))
            save_stage(bdir, "parse", [asdict(p) for p in pages])
            return pages

        @task(name="figures")
        def t_figures(pages):
            cached = load_stage(bdir, "figures")
            if cached is not None:
                logger.info("resuming, skipping figures")
                return [Figure(**c) for c in cached]
            figs = extract_figures(
                pdf_path, book, bdir / "figures", pages,
                progress=lambda step, total: progress.update(
                    fig_bar, total=total, completed=step))
            save_stage(bdir, "figures", [asdict(f) for f in figs])
            return figs

        @task(name="chunks")
        def t_chunks(pages):
            cached = load_stage(bdir, "chunks")
            if cached is not None:
                logger.info("resuming, skipping chunks")
                return [Chunk(**c) for c in cached]
            chunks = chunk_pages(pages, book)
            progress.update(chunk_bar, total=len(chunks), completed=len(chunks))
            save_stage(bdir, "chunks", [asdict(c) for c in chunks])
            return chunks

        @task(name="classify")
        def t_classify(chunks, figures):
            cached = load_stage(bdir, "classifications")
            if cached is not None:
                logger.info("resuming, skipping classify")
                return [Classification(**c) for c in cached]
            cls = classify_and_rank(
                chunks, figures, client,
                progress=lambda step, total: progress.update(
                    cls_bar, total=total, completed=step))
            save_stage(bdir, "classifications", [asdict(c) for c in cls])
            return cls

        @task(name="store")
        def t_store(chunks, cls, figures):
            store_records(chunks, cls, embedder, bdir / "store.lance",
                          figures=figures)
            save_stage(bdir, "done", {"chunks": len(chunks),
                                      "figures": len(figures)})
            logger.info("store written: %d chunks, %d figures",
                        len(chunks), len(figures))

        pages = t_parse()
        figures = t_figures(pages)
        chunks = t_chunks(pages)
        cls = t_classify(chunks, figures)
        t_store(chunks, cls, figures)

    logger.info("done: %s", bdir)