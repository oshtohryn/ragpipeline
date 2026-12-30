"""Classify throughput bench: serial vs parallel workers vs batched prompts.

Usage:
    python scripts/bench_classify.py [--slug rf-circuit-design-second-edition-chris-bowick]
                                     [--max-chunks 48] [--config config.yaml]

Reconstructs Chunk objects from a stored gold table (the store keeps the
classified text), then times ``classify_and_rank`` under four strategies:

    A  workers=1 batch=1   baseline: one LLM call per chunk, serial
    B  workers=4 batch=1   parallel single-chunk calls
    C  workers=1 batch=8   batched prompts, serial
    D  workers=4 batch=8   both wins combined

Prints wall-clock seconds and LLM call counts per strategy. Call counts are
the point: batching cuts round-trips to the local llama-server, which is
where ingest time (and money, on a metered server) actually goes.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path


def _chunks_from_store(store_path: Path, max_chunks: int):
    """Rebuild Chunk objects from the gold table for benching."""
    import lancedb

    from ragpipeline.models import Chunk
    from ragpipeline.store import TABLE
    db = lancedb.connect(str(store_path))
    if TABLE not in db.table_names():
        raise SystemExit(f"no store table at {store_path}")
    rows = db.open_table(TABLE).to_arrow().to_pylist()[:max_chunks]
    chunks = []
    for r in rows:
        chunks.append(Chunk(chunk_id=r["chunk_id"], book=r.get("book", ""),
                            text=r["text"], page_start=r.get("page_start") or 1,
                            page_end=r.get("page_end") or 1,
                            heading=r.get("heading") or ""))
    return chunks


class CountingClient:
    """LLMClient wrapper that counts chat_json round-trips."""

    def __init__(self, inner):
        self._inner = inner
        self.calls = 0

    def chat_json(self, system, user, max_tokens=300):
        self.calls += 1
        return self._inner.chat_json(system, user, max_tokens=max_tokens)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slug", default="rf-circuit-design-second-edition-chris-bowick")
    ap.add_argument("--max-chunks", type=int, default=48)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--only", default=None,
                    help="comma-separated strategy letters to run (e.g. C,D)")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    from ragpipeline.config import load_config
    from ragpipeline.llm import LLMClient
    from ragpipeline.stages.classify import classify_and_rank

    cfg = load_config(args.config)
    data_dir = Path(cfg.data_dir)
    store = data_dir / args.slug / "gold" / "store.lance"
    if not store.exists():
        store = data_dir / args.slug / "store.lance"
    chunks = _chunks_from_store(store, args.max_chunks)
    client = CountingClient(LLMClient(cfg))
    print(f"bench: {len(chunks)} chunks from {args.slug}\n")

    all_strategies = [
        ("A", "A serial  batch=1 ", dict(workers=1, batch_size=1)),
        ("B", "B workers=4 batch=1", dict(workers=4, batch_size=1)),
        ("C", "C serial  batch=8 ", dict(workers=1, batch_size=8)),
        ("D", "D workers=4 batch=8", dict(workers=4, batch_size=8)),
    ]
    only = {s.strip().upper() for s in args.only.split(",")} if args.only else None
    strategies = [st for st in all_strategies if only is None or st[0] in only]
    for _letter, label, kw in strategies:
        client.calls = 0
        t0 = time.perf_counter()
        out = classify_and_rank(chunks, [], client, **kw)
        wall = time.perf_counter() - t0
        print(f"{label:24s} {wall:7.1f}s  calls={client.calls:3d}  "
              f"classified={len(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
