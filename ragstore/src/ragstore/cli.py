"""ragstore CLI: search / ask / figures against local stores."""
import argparse
import json
import os
import sys
from dataclasses import asdict

from .embed import HttpEmbedder
from .errors import RagStoreError
from .store import open_store


def _make_client():
    """httpx client factory (module-level so tests can monkeypatch)."""
    import httpx
    return httpx.Client(timeout=120.0)


def _embedder_from_args(args):
    """HttpEmbedder when an embed URL is configured (flag or env), else None."""
    url = getattr(args, "embed_url", None) or os.environ.get("RAGSTORE_EMBED_URL")
    if not url:
        return None
    model = (getattr(args, "embed_model", None)
             or os.environ.get("RAGSTORE_EMBED_MODEL") or "bge-m3")
    return HttpEmbedder(url, model)


def _record_line(i, r) -> str:
    summary = (r.summary or r.text or "").strip().replace("\n", " ")
    return (f"[{i}] {r.chunk_id} ({r.source or '?'} | {r.kind} "
            f"{r.score:.2f}) {summary[:80]}")


def _cmd_search(args) -> int:
    store = open_store(args.book, data_dir=args.data_dir)
    embedder = _embedder_from_args(args)
    filters = {}
    if args.kind:
        filters["kind"] = args.kind
    if args.source:
        filters["source"] = args.source
    records = store.search(args.query, k=args.k,
                           filters=filters or None, embedder=embedder)
    if args.json:
        print(json.dumps([asdict(r) for r in records], indent=2,
                         default=str))
    else:
        for i, r in enumerate(records, 1):
            print(_record_line(i, r))
        if not records:
            print("no results")
    return 0


def _cmd_figures(args) -> int:
    store = open_store(args.book, data_dir=args.data_dir)
    figures = store.figures()
    if not figures:
        print("no figures")
        return 0
    for fig in figures:
        page = f"p{fig.page_no}" if fig.page_no is not None else "p?"
        caption = fig.caption or str(fig.image_path)
        print(f"{fig.figure_id}  {page}  {caption}")
    return 0


SYSTEM_PROMPT = (
    "You answer questions about stored documents using ONLY the retrieved "
    "context. Cite sources by [n]. If the context doesn't contain the "
    "answer, say so."
)

DEFAULT_LLM_URL = "http://127.0.0.1:9931/v1"
DEFAULT_LLM_MODEL = "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"


def _cmd_ask(args) -> int:
    store = open_store(args.book, data_dir=args.data_dir)
    embedder = _embedder_from_args(args)
    # retrieve once; keep records so we can print sources after answering
    records = store.search(args.question, k=args.k, embedder=embedder)
    context = store.context(args.question, k=args.k, embedder=embedder)
    if not context:
        print("no relevant context found")
        return 0
    llm_url = (args.llm_url or os.environ.get("RAGSTORE_LLM_URL")
               or DEFAULT_LLM_URL).rstrip("/")
    llm_model = (args.llm_model or os.environ.get("RAGSTORE_LLM_MODEL")
                 or DEFAULT_LLM_MODEL)
    body = {
        "model": llm_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": context + "\n\nQuestion: " + args.question},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 800,
    }
    import httpx
    client = _make_client()
    try:
        resp = client.post(f"{llm_url}/chat/completions", json=body)
        resp.raise_for_status()
        answer = resp.json()["choices"][0]["message"]["content"]
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        print(f"error: llm request failed: {exc}", file=sys.stderr)
        return 2
    finally:
        client.close()
    print(answer)
    print("--- sources ---")
    for i, r in enumerate(records, 1):
        page = (f"p{r.page_start}-{r.page_end}"
                if r.page_start is not None else "p?")
        print(f"[{i}] {r.chunk_id} ({r.source or '?'} | {r.kind} | {page})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ragstore",
                                description="Read-only SDK CLI for ragpipeline stores")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("search", help="search one store")
    s.add_argument("query")
    s.add_argument("--book", required=True, help="store slug or path")
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--kind", help="filter by kind (argument|quote|concept|figure)")
    s.add_argument("--source", help="filter by source")
    s.add_argument("--data-dir", help="default: RAGSTORE_DATA_DIR or ./data")
    s.add_argument("--embed-url", help="OpenAI-compatible embeddings endpoint")
    s.add_argument("--embed-model", default=None)
    s.add_argument("--json", action="store_true", help="emit records as JSON")
    s.set_defaults(func=_cmd_search)

    f = sub.add_parser("figures", help="list figure images for a store")
    f.add_argument("--book", required=True)
    f.add_argument("--data-dir")
    f.set_defaults(func=_cmd_figures)

    a = sub.add_parser("ask", help="retrieve + answer via local LLM")
    a.add_argument("question")
    a.add_argument("--book", required=True)
    a.add_argument("--k", type=int, default=5)
    a.add_argument("--data-dir")
    a.add_argument("--embed-url")
    a.add_argument("--embed-model", default=None)
    a.add_argument("--llm-url")
    a.add_argument("--llm-model")
    a.set_defaults(func=_cmd_ask)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except RagStoreError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
