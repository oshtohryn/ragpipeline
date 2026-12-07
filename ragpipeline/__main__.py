"""CLI: python -m ragpipeline ingest|search|ingest-url|crawl|..."""
import argparse
import sys
from pathlib import Path
from urllib.parse import urlparse

from ragpipeline.config import load_config
from ragpipeline.store import Embedder, search


def build_embedder(model_name: str):
    return Embedder(model_name)


def _source_slug(url: str) -> str:
    host = urlparse(url).netloc or "local"
    return host.replace("www.", "").replace(".", "-")


def cmd_ingest(args):
    from ragpipeline.flow import run_ingest
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model)
    run_ingest(Path(args.pdf), cfg, Path(cfg.data_dir), embedder=embedder)


def cmd_ingest_url(args):
    from ragpipeline.fetchers.url import fetch_url
    from ragpipeline.flow import run_source
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model)
    slug = _source_slug(args.url)
    doc = fetch_url(args.url, source=slug)
    run_source([doc], cfg, Path(cfg.data_dir), slug, embedder=embedder)


def cmd_crawl(args):
    from ragpipeline.fetchers.sitemap import crawl_site
    from ragpipeline.flow import run_source
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model)
    slug = _source_slug(args.url)
    docs = crawl_site(args.url, source=slug, max_pages=args.max_pages,
                      delay=args.delay)
    if not docs:
        print("no pages fetched")
        return
    run_source(docs, cfg, Path(cfg.data_dir), slug, embedder=embedder)


def cmd_ingest_reddit(args):
    from ragpipeline.fetchers.reddit import fetch_reddit
    from ragpipeline.flow import run_source
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model)
    slug = f"reddit-r-{args.subreddit.lower()}"
    docs = fetch_reddit(args.subreddit, limit=args.limit, sort=args.sort)
    if not docs:
        print("no threads fetched")
        return
    run_source(docs, cfg, Path(cfg.data_dir), slug, embedder=embedder)


def cmd_ingest_file(args):
    from ragpipeline.fetchers.url import fetch_file
    from ragpipeline.flow import run_source
    from ragpipeline.utils import slugify
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model)
    slug = slugify(Path(args.path).stem)
    doc = fetch_file(args.path)
    run_source([doc], cfg, Path(cfg.data_dir), slug, embedder=embedder)


def cmd_search(args):
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model)
    data_dir = Path(cfg.data_dir)

    if args.all:
        stores = sorted(data_dir.glob("*/store.lance"))
        if not stores:
            print("no stores found under", data_dir)
            return
        hits = []
        for db in stores:
            for h in search(db, embedder, args.query, k=args.k):
                hits.append(h)
        hits.sort(key=lambda r: -(r.score or 0.0))
        hits = hits[: args.k]
    else:
        db = data_dir / args.book / "store.lance"
        hits = search(db, embedder, args.query, k=args.k)

    if not hits:
        print("no results")
        return
    for h in hits:
        fig = f" [fig:{h.figure_id}]" if h.figure_id else ""
        src = f" ({h.source})" if h.source else ""
        print(f"- [{h.kind} {h.score:.2f}] p{h.page_start}-{h.page_end}"
              f"{fig}{src}")
        print(f"  {h.summary}")
        if h.source_url:
            print(f"  {h.source_url}")


def main(argv=None):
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

    pr = sub.add_parser("ingest-reddit", help="ingest a subreddit")
    pr.add_argument("subreddit")
    pr.add_argument("--config", default="config.yaml")
    pr.add_argument("--limit", type=int, default=25)
    pr.add_argument("--sort", default="top",
                    choices=["top", "hot", "new"])
    pr.set_defaults(func=cmd_ingest_reddit)

    pf = sub.add_parser("ingest-file", help="ingest a local .txt/.md/.html")
    pf.add_argument("path")
    pf.add_argument("--config", default="config.yaml")
    pf.set_defaults(func=cmd_ingest_file)

    ps = sub.add_parser("search", help="search ingested knowledge")
    ps.add_argument("query")
    ps.add_argument("--config", default="config.yaml")
    ps.add_argument("--book", help="book/source slug under data_dir")
    ps.add_argument("--all", action="store_true",
                    help="search every store under data_dir")
    ps.add_argument("--k", type=int, default=8)
    ps.set_defaults(func=cmd_search)

    args = p.parse_args(argv)
    if args.cmd == "search" and not args.all and not args.book:
        p.error("search requires --book <slug> or --all")
    args.func(args)


if __name__ == "__main__":
    main()