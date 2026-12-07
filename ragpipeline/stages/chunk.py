"""Chunk stage: pages/documents -> paragraph-accumulated chunks with overlap."""
import re

from ragpipeline.models import Chunk, Document, Page

TARGET_TOKENS = 900
OVERLAP_TOKENS = 150
CHARS_PER_TOKEN = 4

_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def _tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def _pack_paragraphs(paras: list[tuple[str, int, str]], book: str,
                     start_index: int = 0) -> list[Chunk]:
    """Accumulate (text, page_no, heading) paragraphs into chunks.

    Chunks reach ~TARGET_TOKENS chars; the tail (>= OVERLAP_TOKENS chars)
    carries over as overlap for the next chunk. A chunk's heading is the
    heading of its last paragraph. Chunk ids are numbered from
    start_index so multiple sections/documents stay sequential.
    """
    target_chars = TARGET_TOKENS * CHARS_PER_TOKEN
    overlap_chars = OVERLAP_TOKENS * CHARS_PER_TOKEN

    chunks: list[Chunk] = []
    buf: list[tuple[str, int, str]] = []
    buf_len = 0

    def flush():
        nonlocal buf, buf_len
        if not buf:
            return
        text = "\n\n".join(t for t, _, _ in buf)
        chunks.append(Chunk(
            chunk_id=f"{book}-c{start_index + len(chunks):05d}",
            book=book,
            text=text,
            page_start=min(p for _, p, _ in buf),
            page_end=max(p for _, p, _ in buf),
            heading=buf[-1][2],
        ))
        # carry tail paragraphs as overlap for the next chunk
        tail: list[tuple[str, int, str]] = []
        tail_len = 0
        for item in reversed(buf):
            if tail_len >= overlap_chars:
                break
            tail.insert(0, item)
            tail_len += len(item[0])
        buf, buf_len = (list(tail), tail_len) if chunks else ([], 0)

    for para in paras:
        buf.append(para)
        buf_len += len(para[0])
        if buf_len >= target_chars:
            flush()
    flush()
    return chunks


def chunk_pages(pages: list[Page], book: str) -> list[Chunk]:
    if not pages:
        return []

    # (text, page_no, heading) per paragraph, in document order;
    # a page without headings inherits the previous heading
    paras: list[tuple[str, int, str]] = []
    heading = ""
    for page in pages:
        if page.headings:
            heading = page.headings[-1]
        for para in page.text.split("\n\n"):
            para = para.strip()
            if para:
                paras.append((para, page.page_no, heading))
    return _pack_paragraphs(paras, book)


def chunk_document(doc: Document, book: str) -> list[Chunk]:
    """Structure-aware chunking for a fetched Document.

    Splits the text on ATX markdown headings (#..######), keeps a heading
    path stack ("Alpha > Beta"), and packs paragraphs within each section.
    Text with no headings falls back to whole-document packing with
    doc.title as the heading — identical to the legacy chunk_pages path.
    """
    text = doc.text or ""
    if not text.strip():
        return []

    if not _HEADER_RE.search(text):
        paras = [(p.strip(), 1, doc.title or "")
                 for p in text.split("\n\n") if p.strip()]
        return _pack_paragraphs(paras, book)

    chunks: list[Chunk] = []
    stack: list[tuple[int, str]] = []  # (level, title)
    sections: list[tuple[str, str]] = []  # (heading path, section text)
    path = doc.title or ""
    pos = 0
    for m in _HEADER_RE.finditer(text):
        level = len(m.group(1))
        title = m.group(2).strip()
        pre = text[pos:m.start()]
        if pre.strip():
            sections.append((path, pre))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        path = " > ".join(t for _, t in stack)
        pos = m.end()
    if text[pos:].strip():
        sections.append((path, text[pos:]))

    for sec_path, sec_text in sections:
        paras = [(p.strip(), 1, sec_path)
                 for p in sec_text.split("\n\n") if p.strip()]
        if paras:
            chunks.extend(_pack_paragraphs(paras, book,
                                           start_index=len(chunks)))
    return chunks