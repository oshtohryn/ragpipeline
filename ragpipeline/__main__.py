"""CLI: python -m ragpipeline ingest|search ..."""
import argparse
import sys
from pathlib import Path

from ragpipeline.config import load_config
from ragpipeline.store import Embedder, search


def build_embedder(model_name: str):
    return Embedder(model_name)


def cmd_ingest(args):
    from ragpipeline.flow import run_ingest
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model)
    run_ingest(Path(args.pdf), cfg, Path(cfg.data_dir), embedder=embedder)


def cmd_search(args):
    cfg = load_config(args.config)
    embedder = build_embedder(cfg.embed_model)
    db = Path(cfg.data_dir) / args.book / "store.lance"
    hits = search(db, embedder, args.query, k=args.k)
    if not hits:
        print("no results")
        return
    for h in hits:
        fig = f" [fig:{h.figure_id}]" if h.figure_id else ""
        print(f"- [{h.kind} {h.score:.2f}] p{h.page_start}-{h.page_end}{fig}")
        print(f"  {h.summary}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="ragpipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest", help="ingest a book PDF")
    pi.add_argument("pdf")
    pi.add_argument("--config", default="config.yaml")
    pi.set_defaults(func=cmd_ingest)

    ps = sub.add_parser("search", help="search an ingested book")
    ps.add_argument("query")
    ps.add_argument("--config", default="config.yaml")
    ps.add_argument("--book", required=True, help="book slug under data_dir")
    ps.add_argument("--k", type=int, default=8)
    ps.set_defaults(func=cmd_search)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()