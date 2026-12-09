from pathlib import Path

from ragpipeline.stages.parse import parse_pdf
from tests.fixtures import make_pdf


def _pdf(tmp_path, pages):
    return make_pdf(tmp_path / "book.pdf", pages)


def test_parse_synthetic_pdf_page_count_and_text(tmp_path):
    pdf = _pdf(tmp_path, [
        {"text": "CHAPTER ONE\nSkin depth is the distance into a conductor "
                  "where current density falls. The formula involves the "
                  "square root of resistivity and frequency."},
        {"text": "Second page of body text that is long enough to not be "
                  "flagged as sparse at all."},
    ])
    pages = parse_pdf(pdf)
    assert len(pages) == 2
    assert pages[0].page_no == 1
    assert "Skin depth" in pages[0].text
    assert pages[1].text.startswith("Second page")


def test_sparse_page_flagged(tmp_path):
    pdf = _pdf(tmp_path, [
        {"text": "Body text page with plenty of characters to be non-sparse."},
        {"image": True},
    ])
    pages = parse_pdf(pdf)
    assert pages[0].sparse is False
    assert pages[1].sparse is True


def test_headings_detected(tmp_path):
    pdf = _pdf(tmp_path, [
        {"text": "IMPEDANCE MATCHING\nMatching networks transform impedances "
                  "between source and load for maximum power transfer in RF."},
    ])
    pages = parse_pdf(pdf)
    assert "IMPEDANCE MATCHING" in pages[0].headings


def test_progress_called_per_page(tmp_path):
    pdf = _pdf(tmp_path, [{"text": "x" * 100}, {"text": "y" * 100}])
    calls = []
    parse_pdf(pdf, progress=lambda step, total: calls.append((step, total)))
    assert calls == [(1, 2), (2, 2)]
