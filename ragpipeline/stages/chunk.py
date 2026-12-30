"""Chunk stage: pages/documents -> paragraph-accumulated chunks with overlap."""
import re

from ragpipeline.models import Chunk, Document, Page

TARGET_TOKENS = 900
OVERLAP_TOKENS = 150
SMALL_TOKENS = 300
PARENT_TOKENS = 1500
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

def small_to_big(chunks: list[Chunk], book: str) -> list[Chunk]:
    """Regroup chunks into ~300-token children under ~1500-token parents.

    Small-to-big retrieval (LangChain's ParentDocumentRetriever idea):
    the indexed granularity is the small child, so embeddings and FTS
    match on focused text, while each child carries parent_id and
    parent_text so a consumer can return the bigger context around a
    hit. Parents group consecutive children in document order.
    """
    kids: list[Chunk] = []
    for ch in chunks:
        paras = [p.strip() for p in (ch.text or "").split("\n\n")
                 if p.strip()]
        if not paras:
            continue
        small_limit = SMALL_TOKENS * CHARS_PER_TOKEN
        groups: list[list[str]] = []
        cur: list[str] = []
        cur_len = 0
        for p in paras:
            if cur and cur_len + len(p) > small_limit:
                groups.append(cur)
                cur, cur_len = [], 0
            cur.append(p)
            cur_len += len(p)
        if cur:
            groups.append(cur)
        parent_limit = PARENT_TOKENS * CHARS_PER_TOKEN
        pcur: list[list[str]] = []
        plen = 0
        for g in groups:
            glen = sum(len(x) + 2 for x in g)
            if pcur and plen + glen > parent_limit:
                _emit_parent(kids, ch, book, pcur)
                pcur, plen = [], 0
            pcur.append(g)
            plen += glen
        if pcur:
            _emit_parent(kids, ch, book, pcur)
    return kids


def _emit_parent(kids: list[Chunk], ch: Chunk, book: str,
                 groups: list[list[str]]) -> None:
    parent_id = f"{ch.chunk_id}-p{sum(1 for k in kids if k.parent_text)}"
    parent_text = "\n\n".join(p for g in groups for p in g)
    for g in groups:
        child = Chunk(
            chunk_id=f"{ch.chunk_id}-s{len(kids)}",
            book=book,
            text="\n\n".join(g),
            page_start=ch.page_start,
            page_end=ch.page_end,
            heading=ch.heading,
            parent_id=parent_id,
            parent_text=parent_text,
        )
        kids.append(child)


_TS_RE = re.compile(r"^\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]\s")


def _fmt_window_ts(sec: int) -> str:
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def chunk_transcript(doc: Document, book: str) -> list[Chunk]:
    """Window chunking for timestamped transcript text.

    Lines starting with `[mm:ss]` or `[h:mm:ss]` open a new window;
    untimestamped lines append to the window they follow. Windows pack
    to TARGET_TOKENS * CHARS_PER_TOKEN chars. Heading carries the window
    start timestamp; page_start/page_end are the window's whole-minute
    start/end so retrieval can cite the video position.
    """
    target_chars = TARGET_TOKENS * CHARS_PER_TOKEN

    # group lines into (start_sec | None, [lines]) segments
    segments: list[tuple[int | None, list[str]]] = []
    for line in (doc.text or "").splitlines():
        if not line.strip():
            continue
        m = _TS_RE.match(line)
        if m:
            if m.group(3) is not None:  # [h:mm:ss]
                sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 \
                    + int(m.group(3))
            else:  # [mm:ss]
                sec = int(m.group(1)) * 60 + int(m.group(2))
            segments.append((sec, [line]))
        elif segments:
            segments[-1][1].append(line)
        else:
            segments.append((None, [line]))
    if not segments:
        return []

    chunks: list[Chunk] = []
    cur_start: int | None = None
    cur_end: int | None = None
    cur_lines: list[str] = []

    def flush():
        nonlocal cur_start, cur_end, cur_lines
        if not cur_lines:
            return
        text = "\n".join(cur_lines)
        start_min = (cur_start or 0) // 60
        end_min = (cur_end or cur_start or 0) // 60
        if cur_start is not None:
            heading = f"[{_fmt_window_ts(cur_start)}] {doc.title or ''}"
        else:
            # window opened by untimestamped lines: no bogus "[]" prefix
            heading = doc.title or ""
        chunks.append(Chunk(
            chunk_id=f"{book}-c{len(chunks):05d}", book=book, text=text,
            page_start=start_min, page_end=max(end_min, start_min),
            heading=heading))
        cur_start, cur_end, cur_lines = None, None, []

    for sec, lines in segments:
        if cur_lines and sum(len(line) for line in cur_lines) >= target_chars:
            flush()
        if cur_start is None and sec is not None:
            cur_start = sec
        cur_lines.extend(lines)
        if sec is not None:
            cur_end = sec
    flush()
    return chunks
