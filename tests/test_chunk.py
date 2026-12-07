from ragpipeline.models import Page
from ragpipeline.stages.chunk import chunk_pages

BOOK = "testbook"


def _page(no, text, headings=None):
    return Page(page_no=no, text=text, headings=headings or [], sparse=False)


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
