import hashlib

from ragpipeline.models import Chunk, Classification, Record
from ragpipeline.store import Embedder, search, store_records


class FakeEmbedder:
    """Deterministic 8-dim vectors from text hash."""

    model_name = "fake"

    def embed(self, texts):
        out = []
        for t in texts:
            h = hashlib.sha1(t.encode()).digest()
            out.append([b / 255.0 for b in h[:8]])
        return out


def _chunk(no, text):
    return Chunk(chunk_id=f"b-c{no:05d}", book="b", text=text,
                 page_start=1, page_end=2, heading="H")


def _cls(no, kind, score, summary):
    return Classification(chunk_id=f"b-c{no:05d}", kind=kind, score=score,
                          summary=summary)


def test_store_and_search_roundtrip(tmp_path):
    db = tmp_path / "store.lance"
    chunks = [_chunk(0, "skin depth and conductor losses"),
              _chunk(1, "impedance matching networks")]
    cls = [_cls(0, "concept", 0.9, "skin depth explanation"),
           _cls(1, "concept", 0.8, "matching networks")]
    store_records(chunks, cls, FakeEmbedder(), db)
    hits = search(db, FakeEmbedder(), "skin depth explanation", k=2)
    assert len(hits) == 2
    assert hits[0].summary == "skin depth explanation"
    assert hits[0].kind == "concept"
    assert hits[0].figure_id is None


def test_filler_records_dropped(tmp_path):
    db = tmp_path / "store.lance"
    chunks = [_chunk(0, "some text"), _chunk(1, "filler text")]
    cls = [_cls(0, "concept", 0.9, "good"), _cls(1, "filler", 0.1, "junk")]
    store_records(chunks, cls, FakeEmbedder(), db)
    hits = search(db, FakeEmbedder(), "good", k=5)
    assert all(h.kind != "filler" for h in hits)
    assert len(hits) == 1


def test_figure_id_linked_from_figures(tmp_path):
    db = tmp_path / "store.lance"
    from ragpipeline.models import Figure
    fig = Figure(figure_id="b-fig0001-9", image_path="x.png", caption="cap",
                 context="ctx", page_no=1)
    chunks = [_chunk(0, "text about the figure")]
    cls = [_cls(0, "figure", 0.9, "figure explanation")]
    store_records(chunks, cls, FakeEmbedder(), db, figures=[fig])
    hits = search(db, FakeEmbedder(), "figure explanation", k=1)
    assert hits[0].figure_id == "b-fig0001-9"