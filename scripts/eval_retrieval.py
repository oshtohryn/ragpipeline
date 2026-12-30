"""Retrieval eval harness: score hit@1 / hit@k / MRR against seeded question files.

Usage:
    python scripts/eval_retrieval.py <slug> [--k 8] [--fail-under 0.5]
                                     [--config config.yaml] [--data-dir DIR]

Reads ``evals/<slug>.jsonl`` (one ``{"q": ..., "relevant": [chunk_id, ...],
"note": ...}`` object per line) and queries ``data/<slug>/gold/store.lance``
(falling back to the legacy flat ``data/<slug>/store.lance``). Exits 1 when
hit@1 is below --fail-under.

Stale question files (chunk_ids that no longer exist after a re-ingest)
score as misses with a warning — never a crash.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

log = logging.getLogger("eval_retrieval")


def load_questions(path: Path) -> list[dict]:
    """Parse a .jsonl question file; blank lines skipped, bad lines raise."""
    questions = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: line {i}: malformed JSON ({exc})") from exc
        if "q" not in obj or "relevant" not in obj:
            raise ValueError(f"{path}: line {i}: needs 'q' and 'relevant' keys")
        questions.append(obj)
    return questions


def hit_at_1(ranks: list[int | None]) -> float:
    return hit_at_k(ranks, 1)


def hit_at_k(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    if not ranks:
        return 0.0
    return sum(1.0 / r for r in ranks if r is not None) / len(ranks)


def _detect_mode(db_path: Path) -> str:
    """'hybrid' when the table has an FTS/INVERTED index, else 'vector'."""
    try:
        import lancedb

        from ragpipeline.store import TABLE
        db = lancedb.connect(str(db_path))
        if TABLE not in db.table_names():
            return "vector"
        indices = db.open_table(TABLE).list_indices()
        for idx in indices:
            # IndexConfig dataclass (index_type="FTS") or dict, depending
            # on the lancedb version
            itype = ""
            if isinstance(idx, dict):
                itype = str(idx.get("index_type", "")).lower()
            else:
                itype = str(getattr(idx, "index_type", "")).lower()
            if "fts" in itype or "inverted" in itype:
                return "hybrid"
        return "vector"
    except Exception:  # noqa: BLE001 - mode detection must never crash the run
        return "vector"


def evaluate(store_path: Path, embedder, questions: list[dict], k: int = 8,
             mode: str = "auto", reranker=None, expand: int = 0) -> dict:
    """Run every question through the selected retrieval strategy.

    mode: 'auto' detects hybrid (FTS index present) vs vector; 'vector'
    and 'hybrid' force one. reranker: cross-encoder applied to the hit
    list before ranking. expand: small-to-big neighbours added around each
    hit after ranking (costs latency + context size, not ranks).

    Returns {"hit@1", "hit@<k>", "mrr", "n", "latency_ms_mean", "mode",
    "context_chars_mean"}.
    """
    from ragpipeline.store import expand_context, search, search_hybrid

    store_path = Path(store_path)
    if mode == "auto":
        mode = _detect_mode(store_path)
    ranks: list[int | None] = []
    latencies: list[float] = []
    ctx_chars: list[int] = []
    known = _known_chunk_ids(store_path)

    for q in questions:
        relevant = set(q.get("relevant") or [])
        if known is not None:
            stale = relevant - known
            if stale:
                log.warning("question %r references unknown chunk_ids: %s",
                            q["q"], sorted(stale))
        t0 = time.perf_counter()
        hits = (search_hybrid(store_path, embedder, q["q"], k=k)
                if mode == "hybrid"
                else search(store_path, embedder, q["q"], k=k))
        records = list(hits)
        if reranker is not None:
            from ragpipeline.store import rerank
            records = rerank(q["q"], records, reranker)
        if expand > 0:
            expand_context(store_path, records, expand)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        ctx_chars.append(sum(len(r.text) for r in records))
        rank = None
        for pos, rec in enumerate(records, 1):
            if rec.chunk_id in relevant:
                rank = pos
                break
        ranks.append(rank)

    return {
        "hit@1": hit_at_1(ranks),
        f"hit@{k}": hit_at_k(ranks, k),
        "mrr": mrr(ranks),
        "n": len(questions),
        "latency_ms_mean": sum(latencies) / len(latencies) if latencies else 0.0,
        "context_chars_mean": (sum(ctx_chars) / len(ctx_chars)
                               if ctx_chars else 0),
        "mode": mode,
    }


def _known_chunk_ids(store_path: Path) -> set[str] | None:
    """All chunk_ids in the store (for stale-reference warnings); None on error."""
    try:
        import lancedb

        from ragpipeline.store import TABLE
        db = lancedb.connect(str(store_path))
        if TABLE not in db.table_names():
            return None
        rows = db.open_table(TABLE).to_arrow().to_pylist()
        return {r["chunk_id"] for r in rows}
    except Exception:  # noqa: BLE001
        return None


def _resolve_store(data_dir: Path, slug: str) -> Path:
    gold = data_dir / slug / "gold" / "store.lance"
    if gold.exists():
        return gold
    legacy = data_dir / slug / "store.lance"
    if legacy.exists():
        return legacy
    raise SystemExit(f"no store for slug {slug!r} under {data_dir}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("slug")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--fail-under", type=float, default=0.5)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--evals-dir", default=None)
    ap.add_argument("--mode", choices=["auto", "vector", "hybrid"],
                    default="auto",
                    help="force a retrieval strategy (default: detect)")
    ap.add_argument("--rerank", action="store_true",
                    help="apply the cross-encoder before ranking")
    ap.add_argument("--expand", type=int, default=0,
                    help="small-to-big neighbours around each hit")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    # imported from the CLI module so tests can monkeypatch it
    from ragpipeline.__main__ import build_embedder
    from ragpipeline.config import load_config

    cfg = load_config(args.config)
    data_dir = Path(args.data_dir or cfg.data_dir)
    store_path = _resolve_store(data_dir, args.slug)
    qfile = Path(args.evals_dir or "evals") / f"{args.slug}.jsonl"
    if not qfile.exists():
        raise SystemExit(f"no question file {qfile}")

    questions = load_questions(qfile)
    embedder = build_embedder(cfg.embed_model, cfg.embed_url, cfg.embed_dim,
                              cfg.embed_batch_size)
    reranker = None
    if args.rerank and cfg.rerank_model:
        from ragpipeline.store import build_reranker
        reranker = build_reranker(cfg.rerank_model)
    res = evaluate(store_path, embedder, questions, k=args.k,
                   mode=args.mode, reranker=reranker, expand=args.expand)

    print(f"store:   {store_path}")
    print(f"mode:    {res['mode']}")
    print(f"n:       {res['n']}")
    print(f"hit@1:   {res['hit@1']:.3f}")
    print(f"hit@{args.k}:   {res[f'hit@{args.k}']:.3f}")
    print(f"mrr:     {res['mrr']:.3f}")
    print(f"latency: {res['latency_ms_mean']:.1f} ms mean")
    if args.expand:
        print(f"context: {res['context_chars_mean']:.0f} chars mean")

    if res["hit@1"] < args.fail_under:
        print(f"FAIL: hit@1 {res['hit@1']:.3f} < fail-under {args.fail_under}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
