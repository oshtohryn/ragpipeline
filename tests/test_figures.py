from ragpipeline.stages.figures import extract_figures
from ragpipeline.stages.parse import parse_pdf
from tests.fixtures import make_pdf

BOOK = "testbook"


def test_content_image_extracted_with_caption(tmp_path):
    pdf = make_pdf(tmp_path / "b.pdf", [
        {"text": "Some body text on this page discussing the network.",
         "image": True,
         "caption": "FIG. 1-1. Skin depth area of a conductor."},
    ])
    pages = parse_pdf(pdf)
    figs = extract_figures(pdf, BOOK, tmp_path / "figs", pages)
    assert len(figs) == 1
    f = figs[0]
    assert f.page_no == 1
    assert "Skin depth area of a conductor" in f.caption
    assert f.image_path.endswith(".png")
    import pathlib
    assert pathlib.Path(f.image_path).exists()
    assert f.figure_id.startswith(f"{BOOK}-fig")


def test_tiny_image_filtered(tmp_path):
    pdf = make_pdf(tmp_path / "b.pdf", [
        {"image": True, "image_size": (20, 20), "text": "x" * 100},
    ])
    pages = parse_pdf(pdf)
    figs = extract_figures(pdf, BOOK, tmp_path / "figs", pages)
    assert figs == []


def test_xref_dedup(tmp_path):
    pdf = make_pdf(tmp_path / "b.pdf", [
        {"text": "page one text here that is long enough to be fine."},
        {"text": "page two text here that is long enough to be fine."},
        {"image_on": [0, 1]},  # same image appears on pages 1 and 2
    ])
    pages = parse_pdf(pdf)
    figs = extract_figures(pdf, BOOK, tmp_path / "figs", pages)
    assert len(figs) == 1
    assert figs[0].page_no == 1


def test_pdf_without_figures_returns_empty(tmp_path):
    pdf = make_pdf(tmp_path / "b.pdf", [
        {"text": "Just words, no images at all on this page whatsoever."},
    ])
    pages = parse_pdf(pdf)
    figs = extract_figures(pdf, BOOK, tmp_path / "figs", pages)
    assert figs == []


def test_sparse_page_image_still_extracted(tmp_path):
    pdf = make_pdf(tmp_path / "b.pdf", [
        {"image": True},  # image-only page, no caption
    ])
    pages = parse_pdf(pdf)
    figs = extract_figures(pdf, BOOK, tmp_path / "figs", pages)
    assert len(figs) == 1
    assert figs[0].caption == ""

def test_punctuation_only_caption_rejected(tmp_path):
    pdf = make_pdf(tmp_path / "b.pdf", [
        {"text": "Body text here discussing the topic in detail.",
         "image": True,
         "caption": "FIG. 1-1."},
    ])
    pages = parse_pdf(pdf)
    figs = extract_figures(pdf, "testbook", tmp_path / "figs", pages)
    assert len(figs) == 1
    assert figs[0].caption == ""
