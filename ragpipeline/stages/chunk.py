"""Chunk stage: pages -> paragraph-accumulated chunks with overlap."""
from ragpipeline.models import Chunk, Page

TARGET_TOKENS = 900
OVERLAP_TOKENS = 150
CHARS_PER_TOKEN = 4


def _tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def chunk_pages(pages: list[Page], book: str) -> list[Chunk]:
    if not pages:
        return []

    # (text, page_no) per paragraph, in document order
    paras: list[tuple[str, int]] = []
    for page in pages:
        for para in page.text.split("\n\n"):
            para = para.strip()
            if para:
                paras.append((para, page.page_no))

    target_chars = TARGET_TOKENS * CHARS_PER_TOKEN
    overlap_chars = OVERLAP_TOKENS * CHARS_PER_TOKEN

    chunks: list[Chunk] = []
    heading = ""
    buf: list[tuple[str, int]] = []
    buf_len = 0

    def flush():
        nonlocal buf, buf_len
        if not buf:
            return
        text = "\n\n".join(t for t, _ in buf)
        chunks.append(Chunk(
            chunk_id=f"{book}-c{len(chunks):05d}",
            book=book,
            text=text,
            page_start=min(p for _, p in buf),
            page_end=max(p for _, p in buf),
            heading=heading,
        ))
        # carry tail paragraphs as overlap for the next chunk
        tail: list[tuple[str, int]] = []
        tail_len = 0
        for item in reversed(buf):
            if tail_len >= overlap_chars:
                break
            tail.insert(0, item)
            tail_len += len(item[0])
        buf, buf_len = (list(tail), tail_len) if chunks else ([], 0)

    for para, page_no in paras:
        page_headings = next((p.headings for p in pages if p.page_no == page_no), [])
        if page_headings:
            heading = page_headings[-1]
        buf.append((para, page_no))
        buf_len += len(para)
        if buf_len >= target_chars:
            flush()
    flush()
    return chunks