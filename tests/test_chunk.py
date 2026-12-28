from ragpipeline.models import Page
from ragpipeline.stages.chunk import chunk_pages, chunk_transcript

BOOK = "testbook"


def _page(no, text, headings=None):
    return Page(page_no=no, text=text, headings=headings or [])


def _para(n_words, word="word"):
    return " ".join([word] * n_words)


def test_paragraph_accumulation_respects_target():
    # target ~900 tokens => ~3600 chars per chunk
    pages = [_page(1, "\n\n".join(_para(100) for _ in range(10)))]
    chunks = chunk_pages(pages, BOOK)
    assert len(chunks) >= 2
    assert all(len(c.text) <= 4200 for c in chunks)  # target + overlap slack


def test_overlap_present():
    paras = [_para(100, f"w{i}") for i in range(12)]
    pages = [_page(1, "\n\n".join(paras))]
    chunks = chunk_pages(pages, BOOK)
    # overlap: the tail of chunk 1 appears at the start of chunk 2
    tail = chunks[0].text[-200:]
    assert tail in chunks[1].text


def test_heading_metadata_carried():
    pages = [
        _page(1, "IMPEDANCE MATCHING\n\n" + _para(100), headings=["IMPEDANCE MATCHING"]),
        _page(2, _para(100)),
    ]
    chunks = chunk_pages(pages, BOOK)
    assert chunks[0].heading == "IMPEDANCE MATCHING"


def test_chunk_ids_and_pages():
    pages = [_page(1, "a" * 100), _page(2, "b" * 100)]
    chunks = chunk_pages(pages, BOOK)
    assert chunks[0].chunk_id.startswith("testbook-c")
    assert chunks[0].book == BOOK
    assert chunks[0].page_start == 1


def test_single_page_pdf():
    pages = [_page(1, "short text")]
    chunks = chunk_pages(pages, BOOK)
    assert len(chunks) == 1
    assert chunks[0].text == "short text"


def test_empty_input():
    assert chunk_pages([], BOOK) == []

# --- chunk_document (structure-aware, for fetched Documents) ---

from ragpipeline.models import Document
from ragpipeline.stages.chunk import chunk_document


def _doc(text, title="t"):
    return Document(doc_id="d1", source="web", title=title, text=text,
                    url="http://x", collected_at="2026-12-07")


def test_chunk_document_no_headers_matches_old_path():
    # parity baseline = the REAL old run_source path: headings=[doc.title]
    text = "para one.\n\npara two.\n\n" * 40
    doc = _doc(text)
    new = chunk_document(doc, "bk")
    old = chunk_pages([_page(1, text, headings=[doc.title])], "bk")
    assert [c.text for c in new] == [c.text for c in old]
    assert all(c.heading == doc.title for c in new)


def test_chunk_document_heading_path():
    text = "# Alpha\n\nintro text\n\n## Beta\n\nbeta text here\n"
    chunks = chunk_document(_doc(text), "bk")
    assert chunks[0].heading == "Alpha"
    assert chunks[-1].heading == "Alpha > Beta"
    assert not any(c.text.lstrip().startswith("#") for c in chunks)


def test_chunk_document_ids_sequential():
    text = "# A\n\n" + ("x " * 900 + "\n\n") * 3 + "# B\n\nmore text\n"
    chunks = chunk_document(_doc(text), "bk")
    assert len(chunks) >= 2
    assert [c.chunk_id for c in chunks] == [f"bk-c{i:05d}" for i in range(len(chunks))]


def test_chunk_document_empty_text():
    assert chunk_document(_doc(""), "bk") == []


def _ts_doc(text, title="Video T"):
    from ragpipeline.models import Document
    return Document(doc_id="d", source="yt-x", title=title, text=text,
                    chunk_hint="transcript")


def test_transcript_small_doc_one_chunk():
    lines = [f"[{m:02d}:{s:02d}] Sentence number {i} about RF layouts."
             for i, (m, s) in enumerate([(0, 0), (0, 15), (0, 30), (0, 45),
                                         (1, 0), (1, 20), (1, 40), (2, 0),
                                         (2, 30), (2, 45)])]
    chunks = chunk_transcript(_ts_doc("\n".join(lines)), BOOK)
    assert len(chunks) == 1
    assert chunks[0].heading == "[00:00] Video T"
    assert chunks[0].page_start == 0
    assert chunks[0].page_end == 2
    assert chunks[0].chunk_id == f"{BOOK}-c00000"


def test_transcript_big_doc_no_text_lost():
    lines = []
    for i in range(60):
        m, s = divmod(i * 20, 60)
        lines.append(f"[{m:02d}:{s:02d}] Body line {i} padded out so the "
                     "transcript grows past the chunk target size.")
    chunks = chunk_transcript(_ts_doc("\n".join(lines)), BOOK)
    assert len(chunks) >= 2
    joined = "\n".join(c.text for c in chunks)
    for i in range(60):
        assert f"Body line {i}" in joined


def test_transcript_continuation_line_joins_window():
    text = "[00:00] First timestamped line.\nThis line continues the same " \
           "window without a timestamp.\n[00:30] Next window line."
    chunks = chunk_transcript(_ts_doc(text), BOOK)
    assert len(chunks) == 1
    assert "window without a timestamp." in chunks[0].text


def test_transcript_hour_timestamp_heading():
    text = "[1:02:03] Hour marked line."
    chunks = chunk_transcript(_ts_doc(text), BOOK)
    assert chunks[0].heading == "[1:02:03] Video T"
    assert chunks[0].page_start == 62  # 3723 s // 60


def test_transcript_heading_without_timestamp():
    # a window opened by untimestamped lines must not get a "[] Title"
    # heading — fall back to the bare title
    from ragpipeline.models import Document
    doc = Document(doc_id="d", source="s", title="RF Basics",
                   text="no timestamp on this line at all\nmore text")
    chunks = chunk_transcript(doc, "b")
    assert chunks[0].heading == "RF Basics"


def test_small_to_big_children_carry_parent_links():
    from ragpipeline.stages.chunk import small_to_big
    paras = [_para(100, f"w{i}") for i in range(12)]
    pages = [_page(1, "\n\n".join(paras))]
    base = chunk_pages(pages, BOOK)
    kids = small_to_big(base, BOOK)
    assert kids
    # children are the small granularity: one paragraph plus slack
    assert all(len(k.text) <= 1600 for k in kids)
    # every child links to a parent that contains it
    for k in kids:
        assert k.parent_id
        assert k.text in k.parent_text
    # parents are the big granularity (~1500 tokens = 6000 chars + slack)
    parents = {k.parent_text for k in kids}
    assert all(len(p) <= 7600 for p in parents)
    # coverage: every original paragraph survives inside some child
    joined = "\n\n".join(k.text for k in kids)
    for p in paras:
        assert p in joined


def test_small_to_big_groups_consecutive_children():
    from ragpipeline.stages.chunk import small_to_big
    pages = [_page(1, "\n\n".join(_para(100) for _ in range(20)))]
    kids = small_to_big(chunk_pages(pages, BOOK), BOOK)
    assert len(kids) > 1
    # parents group consecutive children: fewer parents than children
    assert len({k.parent_id for k in kids}) < len(kids)
