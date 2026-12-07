import lancedb
import pyarrow as pa
import pytest

from helpers import Fake8
from ragstore import open_store
from ragstore.errors import EmbeddingDimensionError, StoreError
from ragstore.store import _build_where


class _WrongDim:
    model_name = "wrong"

    def embed(self, texts):
        return [[0.0] * 1024 for _ in texts]


def test_search_lexical_no_embedder(medallion_store):
    recs = open_store(medallion_store).search("skin effect", k=2)
    assert recs and recs[0].chunk_id == "testbook-c00000"


def test_search_no_index_no_embedder_raises(no_fts_store):
    with pytest.raises(StoreError, match="full-text index"):
        open_store(no_fts_store).search("anything")


def test_search_vector_when_no_index(no_fts_store):
    recs = open_store(no_fts_store).search("q", embedder=Fake8())
    assert 0 < len(recs) <= 8


def test_search_hybrid_with_index(medallion_store):
    recs = open_store(medallion_store).search("skin effect", embedder=Fake8(), k=2)
    assert 0 < len(recs) <= 2


def test_search_dim_mismatch_raises(medallion_store):
    with pytest.raises(EmbeddingDimensionError) as ei:
        open_store(medallion_store).search("q", embedder=_WrongDim())
    assert (ei.value.expected, ei.value.actual) == (8, 1024)


def test_filter_quote_escaping(medallion_store):
    # the fixture's quote record contains "boy's"
    recs = open_store(medallion_store).search("boy", k=5)
    assert any("boy" in r.text for r in recs)
    recs = open_store(medallion_store).search("zzz", k=5, filters={"kind": "quote"})
    # lexical + filter: only the quote row is eligible; "zzz" matches nothing
    assert recs == []
    assert _build_where({"kind": "o'brien"}) == "kind = 'o''brien'"


def test_filter_unknown_column_raises(medallion_store):
    with pytest.raises(ValueError):
        open_store(medallion_store).search("q", filters={"evil": "x"})


def test_search_missing_table_empty(tmp_path):
    lancedb.connect(str(tmp_path / "empty.lance"))
    assert open_store(tmp_path / "empty.lance").search("q") == []
    assert open_store(tmp_path / "empty.lance").search("q", embedder=Fake8()) == []