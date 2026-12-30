import pytest
from ragstore.errors import StoreError

from ragstore import Record, open_store


def test_open_store_slug_medallion(medallion_store, tmp_path):
    s = open_store("testbook", data_dir=tmp_path / "data")
    assert s.store_path == medallion_store
    kinds = sorted(r.kind for r in s.records())
    assert kinds == ["argument", "concept", "quote"]


def test_open_store_slug_legacy_fallback(legacy_store, tmp_path):
    s = open_store("legacybook", data_dir=tmp_path / "data")
    assert s.store_path == tmp_path / "data" / "legacybook" / "store.lance"


def test_open_store_typo_lists_slugs(medallion_store, otherbook_store, tmp_path):
    with pytest.raises(StoreError) as ei:
        open_store("testboook", data_dir=tmp_path / "data")
    msg = str(ei.value)
    assert "testbook" in msg and "otherbook" in msg


def test_open_store_env_data_dir(medallion_store, tmp_path, monkeypatch):
    monkeypatch.setenv("RAGSTORE_DATA_DIR", str(tmp_path / "data"))
    assert open_store("testbook").store_path == medallion_store


def test_open_store_missing_path_raises(tmp_path):
    with pytest.raises(StoreError):
        open_store(tmp_path / "nope.lance")


def test_records_filters_and_limit(medallion_store):
    s = open_store(medallion_store)
    assert len(s.records(kind="quote")) == 1
    assert all(r.source == "testbook" for r in s.records(source="testbook"))
    assert len(s.records(limit=2)) == 2


def test_record_fields(medallion_store):
    r = open_store(medallion_store).records(kind="concept")[0]
    assert isinstance(r, Record)
    assert r.chunk_id == "testbook-c00000"
    assert r.page_start == 1 and r.page_end == 2
    assert "vector" not in r.__dict__


def test_records_missing_table_empty(tmp_path):
    import lancedb
    lancedb.connect(str(tmp_path / "empty.lance"))
    assert open_store(tmp_path / "empty.lance").records() == []
