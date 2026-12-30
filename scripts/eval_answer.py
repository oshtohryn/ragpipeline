"""Answer-quality eval harness: score LLM answers over the store (faithfulness + relevance).

Usage:
    python scripts/eval_answer.py <slug> [--k 8] [--fail-under 0.5]
                                       [--config config.yaml] [--data-dir DIR]
                                       [--evals-dir DIR] [--verbose]

Reads ``evals/<slug>.jsonl`` (the same question files as
``eval_retrieval.py``), retrieves context per question, has the configured
LLM answer from that context only, then scores the pair with a second LLM
call (the judge):

  faithful — fraction of the answer's claims supported by CONTEXT
             (1.0 fully grounded, 0.0 hallucinated)
  relevant — how directly the answer addresses the question

Exits 1 when mean faithfulness is below --fail-under. Unlike the retrieval
harness this one needs a live LLM server; per-question failures are scored
0 and reported, never crash the run.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_retrieval import _resolve_store, load_questions  # noqa: E402

log = logging.getLogger("eval_answer")

ANSWER_SYSTEM = ("Answer the question from CONTEXT only. If CONTEXT does "
                 "not contain the answer, say so. Reply JSON only: "
                 '{"answer": "<your answer>"}')

JUDGE_SYSTEM = ("You are a strict RAG evaluator. Given CONTEXT, QUESTION "
                "and ANSWER, score two numbers:\n"
                "- faithful: fraction of the answer's claims supported by "
                "CONTEXT (1.0 fully grounded, 0.0 hallucinated)\n"
                "- relevant: how directly the answer addresses the question "
                "(1.0 directly answers it)\n"
                'Reply JSON only: {"faithful": <0-1>, "relevant": <0-1>}')


def answer_question(question: str, context: str, client) -> str:
    """One grounded-answer call; raises when the LLM is unreachable."""
    payload = client.chat_json(
        ANSWER_SYSTEM,
        f"CONTEXT:\n{context}\n\nQUESTION: {question}", max_tokens=500)
    if isinstance(payload, dict):
        return str(payload.get("answer", ""))
    return ""


def _clamp(v) -> float:
    try:
        return min(1.0, max(0.0, float(v)))
    except (TypeError, ValueError):
        return 0.0


def judge_answer(context: str, question: str, answer: str,
                 client) -> tuple[float, float]:
    """Faithfulness + relevance of one answer; degrades to (0, 0)."""
    try:
        payload = client.chat_json(
            JUDGE_SYSTEM,
            f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\n"
            f"ANSWER: {answer}", max_tokens=100)
    except Exception as exc:  # noqa: BLE001 - a dead judge scores 0, not crashes
        log.warning("judge call failed: %s", exc)
        return 0.0, 0.0
    if not isinstance(payload, dict):
        return 0.0, 0.0
    return _clamp(payload.get("faithful")), _clamp(payload.get("relevant"))


def evaluate(store_path: Path, embedder, questions: list[dict], client,
             k: int = 8) -> dict:
    """Retrieve → answer → judge for every question.

    Returns {"faithful", "relevant", "n", "errors", "rows"}; means skip
    nothing (errored questions count as 0 so a dead server fails the gate).
    """
    from ragpipeline.store import format_context, search_hybrid

    rows = []
    for q in questions:
        row = {"q": q["q"], "faithful": 0.0, "relevant": 0.0, "error": None}
        try:
            hits = list(search_hybrid(store_path, embedder, q["q"], k=k))
            context = format_context(hits)
            answer = answer_question(q["q"], context, client)
            row["faithful"], row["relevant"] = judge_answer(
                context, q["q"], answer, client)
        except Exception as exc:  # noqa: BLE001 - one bad question must not sink the run
            row["error"] = str(exc)
            log.warning("question %r failed: %s", q["q"], exc)
        rows.append(row)

    n = len(rows) or 1
    return {
        "faithful": sum(r["faithful"] for r in rows) / n,
        "relevant": sum(r["relevant"] for r in rows) / n,
        "n": len(rows),
        "errors": sum(1 for r in rows if r["error"]),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("slug")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--fail-under", type=float, default=0.5)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--evals-dir", default=None)
    ap.add_argument("--verbose", action="store_true",
                    help="print per-question scores")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    # imported from the CLI module so tests can monkeypatch it
    from ragpipeline import __main__ as cli
    from ragpipeline.config import load_config
    from ragpipeline.llm import LLMClient

    cfg = load_config(args.config)
    data_dir = Path(args.data_dir or cfg.data_dir)
    store_path = _resolve_store(data_dir, args.slug)
    qfile = Path(args.evals_dir or "evals") / f"{args.slug}.jsonl"
    if not qfile.exists():
        raise SystemExit(f"no question file {qfile}")

    questions = load_questions(qfile)
    embedder = cli.build_embedder(cfg.embed_model, cfg.embed_url,
                                  cfg.embed_dim, cfg.embed_batch_size)
    res = evaluate(store_path, embedder, questions, LLMClient(cfg), k=args.k)

    print(f"store:    {store_path}")
    print(f"n:        {res['n']}")
    print(f"faithful: {res['faithful']:.3f} mean")
    print(f"relevant: {res['relevant']:.3f} mean")
    if res["errors"]:
        print(f"errors:   {res['errors']}/{res['n']} questions failed "
              "(scored 0)")
    if args.verbose:
        for r in res["rows"]:
            flag = f" ERROR {r['error']}" if r["error"] else ""
            print(f"  [{r['faithful']:.2f}/{r['relevant']:.2f}] "
                  f"{r['q'][:70]}{flag}")

    if res["faithful"] < args.fail_under:
        print(f"FAIL: faithful {res['faithful']:.3f} < fail-under "
              f"{args.fail_under}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
