"""Classify & rank stage: batched LLM calls (one call per N chunks)."""
from ragpipeline.llm import LLMClient, parse_classification
from ragpipeline.models import Chunk, Classification, Figure

MAX_CHUNK_CHARS = 1500

PROMPT_TEMPLATE = """You are analyzing a passage from a technical source
(book chapter, Q&A thread, or video transcript).

Classify the passage into exactly one kind:
- argument: a key claim, reasoning, or conclusion the author defends
- quote: a memorable or highly quotable line
- concept: an explanation of a concept, technique, or principle
- figure: the passage is primarily about or anchored to a figure/diagram
- filler: boilerplate, table of contents, references, ads, trivial text

Also give:
- score: 0.0-1.0 how valuable this passage is as a "best piece" of the book
- summary: one line describing what the passage is about

Respond with ONLY a JSON object: {{"kind": ..., "score": ..., "summary": ...}}

Passage:
{text}
"""

BATCH_PROMPT_TEMPLATE = """You are analyzing {n} passages from a technical
source (book chapter, Q&A thread, or video transcript).

Classify each passage into exactly one kind:
- argument: a key claim, reasoning, or conclusion the author defends
- quote: a memorable or highly quotable line
- concept: an explanation of a concept, technique, or principle
- figure: the passage is primarily about or anchored to a figure/diagram
- filler: boilerplate, table of contents, references, ads, trivial text

Also give each passage:
- score: 0.0-1.0 how valuable this passage is as a "best piece" of the book
- summary: one line describing what the passage is about

Respond with ONLY a JSON array, one object per passage, keyed by its
number: [{{"n": 1, "kind": ..., "score": ..., "summary": ...}}, ...]

Passages:
{blocks}
"""

SYSTEM = "You are a precise literary and technical analyst. Reply with JSON only."


def _figure_captions(figures: list[Figure], chunk: Chunk) -> str:
    near = [f for f in figures
            if f.page_no >= chunk.page_start and f.page_no <= chunk.page_end
            and f.caption]
    if not near:
        return ""
    return "\nFigures on these pages:\n" + "\n".join(
        f"- {f.caption}" for f in near)


def _batch_blocks(batch: list[Chunk], figures: list[Figure]) -> str:
    blocks = []
    for i, chunk in enumerate(batch):
        text = chunk.text[:MAX_CHUNK_CHARS]
        caps = _figure_captions(figures, chunk)
        blocks.append(f"Passage {i + 1}:\n{text}{caps}")
    return "\n\n".join(blocks)


def _parse_batch(payload, batch: list[Chunk]) -> list[Classification] | None:
    """Map a JSON-array response back onto the batch's chunks by number.
    Returns None when the response is unusable (caller falls back to
    one call per chunk for this batch)."""
    if not isinstance(payload, list):
        return None
    by_n = {}
    for item in payload:
        if isinstance(item, dict) and isinstance(item.get("n"), int):
            by_n[item["n"]] = item
    out = []
    for i, chunk in enumerate(batch):
        item = by_n.get(i + 1)
        if item is None:
            return None
        out.append(parse_classification(item, chunk.chunk_id))
    return out


def classify_and_rank(chunks: list[Chunk], figures: list[Figure],
                      client: LLMClient, progress=None,
                      workers: int = 1,
                      batch_size: int = 8) -> list[Classification]:
    """Classify every chunk via the LLM.

    Passages travel in batches of `batch_size` per call — a 160-chunk
    source is ~20 calls instead of ~160, which is the cheapest speed and
    token win available. workers > 1 fans the batch calls out over a
    thread pool: the local llama-server batches concurrent requests.
    Results keep chunk order (ThreadPoolExecutor.map preserves input
    order).
    """
    total = len(chunks)
    batch_size = max(1, batch_size)
    batches = [chunks[i:i + batch_size]
               for i in range(0, total, batch_size)] or [[]]

    def _one(chunk: Chunk) -> Classification:
        user = (PROMPT_TEMPLATE.format(text=chunk.text[:MAX_CHUNK_CHARS])
                + _figure_captions(figures, chunk))
        return parse_classification(client.chat_json(SYSTEM, user),
                                    chunk.chunk_id)

    def _run(batch: list[Chunk]) -> list[Classification]:
        if len(batch) == 1:
            return [_one(batch[0])]
        user = BATCH_PROMPT_TEMPLATE.format(n=len(batch),
                                            blocks=_batch_blocks(batch, figures))
        # one JSON object per passage (~50-90 tokens each): the default
        # 300-token ceiling would truncate an 8-passage array mid-reply
        max_tokens = 96 * len(batch) + 128
        parsed = _parse_batch(client.chat_json(SYSTEM, user,
                                               max_tokens=max_tokens), batch)
        if parsed is None:  # malformed array -> re-ask this batch one by one
            return [_one(c) for c in batch]
        return parsed

    done = [0]

    def _run_counted(batch):
        out = _run(batch)
        if progress:
            done[0] += len(batch)
            progress(done[0], total)
        return out

    if workers > 1 and len(batches) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return [c for out in pool.map(_run_counted, batches) for c in out]
    return [c for out in (_run_counted(b) for b in batches) for c in out]
