"""Read-only access to ragpipeline LanceDB stores."""
import os
from dataclasses import fields as _dataclass_fields
from pathlib import Path

import lancedb

from .errors import StoreError
from .records import Record

TABLE = "chunks"
STORE_DIR = "store.lance"
_FIELDS = tuple(f.name for f in _dataclass_fields(Record))


def _available_slugs(data_dir: Path) -> list[str]:
    out = []
    if data_dir.is_dir():
        for child in sorted(data_dir.iterdir()):
            if not child.is_dir():
                continue
            if (child / "gold" / STORE_DIR).exists() or (child / STORE_DIR).exists():
                out.append(child.name)
    return out


def open_store(store, data_dir=None) -> "Store":
    """Open a store by path or by slug.

    Slug resolution: explicit data_dir -> RAGSTORE_DATA_DIR env -> ./data.
    Candidates: <dir>/<slug>/gold/store.lance, then <dir>/<slug>/store.lance.
    On a miss, raises StoreError listing available slugs.
    """
    p = Path(store)
    if p.exists():
        return Store(p)
    if data_dir is None:
        data_dir = os.environ.get("RAGSTORE_DATA_DIR", "data")
    base = Path(data_dir)
    for cand in (base / str(store) / "gold" / STORE_DIR,
                 base / str(store) / STORE_DIR):
        if cand.exists():
            return Store(cand)
    slugs = ", ".join(_available_slugs(base)) or "(none)"
    raise StoreError(f"no store for slug '{store}' under {base}; available: {slugs}")


def _row_to_record(row: dict) -> Record:
    """Map a LanceDB row onto Record, ignoring search-only/extra columns."""
    return Record(**{f: row.get(f) for f in _FIELDS})


class Store:
    """Read-only view of one `store.lance` directory."""

    def __init__(self, store_path):
        self.store_path = Path(store_path)

    def _table(self):
        db = lancedb.connect(str(self.store_path))
        if not db.table_exists([TABLE]):
            return None
        return db.open_table(TABLE)

    def records(self, kind: str | None = None, source: str | None = None,
                limit: int = 100) -> list[Record]:
        """Plain table reads; no embedder needed. Empty list if no table."""
        table = self._table()
        if table is None:
            return []
        out = []
        for row in table.to_arrow().to_pylist():
            if kind is not None and row.get("kind") != kind:
                continue
            if source is not None and row.get("source") != source:
                continue
            out.append(_row_to_record(row))
            if len(out) >= limit:
                break
        return out