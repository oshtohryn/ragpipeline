import pytest
from helpers import Fake8
from ragstore.errors import RagStoreError

from ragstore import open_store

lc = pytest.importorskip("langchain_core")


def test_as_retriever_invoke(medallion_store):
    r = open_store(medallion_store).as_retriever(k=2)
    docs = r.invoke("skin effect")
    assert docs and isinstance(docs[0], lc.documents.Document)
    assert "chunk_id" in docs[0].metadata
    assert docs[0].page_content


def test_as_retriever_with_embedder(medallion_store):
    r = open_store(medallion_store).as_retriever(embedder=Fake8(), k=3)
    docs = r.invoke("skin effect")
    assert 0 < len(docs) <= 3


def test_as_retriever_missing_langchain(medallion_store, monkeypatch):
    def boom():
        raise ImportError("no langchain")

    monkeypatch.setattr("ragstore.store._load_lc", boom)
    with pytest.raises(RagStoreError, match=r"ragstore\[langchain\]"):
        open_store(medallion_store).as_retriever()
