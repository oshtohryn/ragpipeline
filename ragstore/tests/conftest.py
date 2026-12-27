"""Fixtures: real LanceDB stores built via the pipeline's own writer.

Test-only dependency on ragpipeline (runtime code never imports it).
"""
import sys
from pathlib import Path

import lancedb
import pytest

# importlib mode doesn't auto-insert test dirs on sys.path (prepend mode
# did); make this dir and the package root importable explicitly. Append,
# never insert(0): the repo's ragstore/ directory would otherwise shadow
# the editable-installed src-layout package as a namespace.
for _p in (str(Path(__file__).resolve().parent),
           str(Path(__file__).resolve().parents[2])):
    if _p not in sys.path:
        sys.path.append(_p)

from helpers import Fake8  # noqa: E402
from ragpipeline.models import Chunk, Classification  # noqa: E402
from ragpipeline.store import store_records  # noqa: E402

_ROWS = [
    # (chunk_no, text, kind, summary)
    (0, "Skin effect crowds current near the conductor surface.", "concept", "skin effect"),
    (1, "The boy's calculator showed resistance rising with frequency.", "quote", "resistance rises"),
    (2, "We should choose litz wire for audio-band windings.", "argument", "litz wire choice"),
]


def _build(root: Path, book: str) -> Path:
    chunks = [
        Chunk(chunk_id=f"{book}-c{i:05d}", book=book, text=text,
              page_start=1, page_end=2, heading="H")
        for i, (_, text, _, _) in enumerate(_ROWS)
    ]
    cls = [
        Classification(chunk_id=c.chunk_id, kind=kind, score=0.4, summary=summary)
        for c, (_, _, kind, summary) in zip(chunks, _ROWS)
    ]
    store_records(chunks, cls, Fake8(), root, meta={"source": book})
    return root


@pytest.fixture
def medallion_store(tmp_path):
    """Store in medallion layout: <tmp>/data/testbook/gold/store.lance."""
    return _build(tmp_path / "data" / "testbook" / "gold" / "store.lance", "testbook")


@pytest.fixture
def legacy_store(tmp_path):
    """Store in legacy flat layout: <tmp>/data/legacybook/store.lance."""
    return _build(tmp_path / "data" / "legacybook" / "store.lance", "legacybook")


@pytest.fixture
def otherbook_store(tmp_path):
    """A second slug so slug-error listing has >1 entry."""
    return _build(tmp_path / "data" / "otherbook" / "store.lance", "otherbook")


@pytest.fixture
def no_fts_store(tmp_path):
    """Same rows as medallion_store but WITHOUT an FTS index.

    Built directly via lancedb (store_records creates FTS best-effort).
    """
    root = tmp_path / "data" / "nofts" / "store.lance"
    rows = []
    emb = Fake8()
    for i, (_, text, kind, summary) in enumerate(_ROWS):
        chunk_id = f"nofts-c{i:05d}"
        rows.append({
            "chunk_id": chunk_id, "book": "nofts", "text": text,
            "kind": kind, "score": 0.4, "summary": summary,
            "page_start": 1, "page_end": 2, "heading": "H",
            "figure_id": None, "source": "nofts", "source_url": None,
            "collected_at": None,
            "vector": emb.embed([text])[0],
        })
    db = lancedb.connect(str(root))
    db.create_table("chunks", data=rows)
    return root