import json

from helpers import Fake8

from ragstore import open_store


def test_context_header_and_records(medallion_store):
    ctx = open_store(medallion_store).context("skin effect", embedder=Fake8())
    assert ctx.startswith("--- retrieved data")
    assert "[1] (" in ctx


def test_context_empty_no_match(medallion_store):
    # lexical path can legitimately match nothing; vector search always
    # returns k nearest rows, so only the lexical path is tested here
    assert open_store(medallion_store).context("zzzz-no-match-qq") == ""


def test_context_truncation(medallion_store):
    ctx = open_store(medallion_store).context(
        "skin effect", max_chars=50, embedder=Fake8())
    assert ctx.endswith("...") and len(ctx) <= 53


def _add_figure(store_path, figure_id="testbook-fig0007-ab12cd34"):
    figdir = store_path.parent / "figures"
    figdir.mkdir(exist_ok=True)
    (figdir / f"{figure_id}.png").write_bytes(b"x")
    return figdir


def test_figures_from_dir(medallion_store):
    _add_figure(medallion_store)
    figs = open_store(medallion_store).figures()
    assert len(figs) == 1
    assert figs[0].figure_id == "testbook-fig0007-ab12cd34"
    assert figs[0].page_no == 7
    assert figs[0].caption == ""


def test_figures_caption_from_manifest(medallion_store):
    _add_figure(medallion_store)
    stages = medallion_store.parent / "stages"
    stages.mkdir()
    (stages / "figures.json").write_text(json.dumps([{
        "figure_id": "testbook-fig0007-ab12cd34",
        "caption": "Skin depth", "context": "ctx", "page_no": 7,
    }]), encoding="utf-8")
    fig = open_store(medallion_store).figures()[0]
    assert fig.caption == "Skin depth" and fig.context == "ctx"


def test_figures_missing_dir_empty(legacy_store):
    assert open_store(legacy_store).figures() == []


def test_figures_sorted(medallion_store):
    _add_figure(medallion_store, "testbook-fig0009-zzzzzzzz")
    _add_figure(medallion_store, "testbook-fig0002-aaaa1111")
    figs = open_store(medallion_store).figures()
    assert [f.figure_id for f in figs] == sorted(f.figure_id for f in figs)
