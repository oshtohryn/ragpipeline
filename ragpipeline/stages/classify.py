"""Classify & rank stage: one LLM call per chunk."""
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

SYSTEM = "You are a precise literary and technical analyst. Reply with JSON only."


def _figure_captions(figures: list[Figure], chunk: Chunk) -> str:
    near = [f for f in figures
            if f.page_no >= chunk.page_start and f.page_no <= chunk.page_end
            and f.caption]
    if not near:
        return ""
    return "\nFigures on these pages:\n" + "\n".join(
        f"- {f.caption}" for f in near)


def classify_and_rank(chunks: list[Chunk], figures: list[Figure],
                      client: LLMClient, progress=None,
                      workers: int = 1) -> list[Classification]:
    """Classify every chunk via the LLM.

    workers > 1 fans the calls out over a thread pool: the local
    llama-server batches concurrent requests, and a 160-chunk source is
    otherwise ~an hour of one-at-a-time calls. Results keep chunk order
    (ThreadPoolExecutor.map preserves input order).
    """
    total = len(chunks)

    def _one(i_chunk):
        i, chunk = i_chunk
        text = chunk.text[:MAX_CHUNK_CHARS]
        user = PROMPT_TEMPLATE.format(text=text) + _figure_captions(figures, chunk)
        payload = client.chat_json(SYSTEM, user)
        cls = parse_classification(payload, chunk.chunk_id)
        if progress:
            progress(i + 1, total)
        return cls

    if workers > 1 and total > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_one, enumerate(chunks)))
    return [_one(ic) for ic in enumerate(chunks)]
