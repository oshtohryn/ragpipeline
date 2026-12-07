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