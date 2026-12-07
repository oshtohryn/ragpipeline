"""Read-only access to ragpipeline LanceDB stores."""
import logging
import os
from dataclasses import fields as _dataclass_fields
from pathlib import Path

import lancedb

from .errors import EmbeddingDimensionError, StoreError
from .records import Record

TABLE = "chunks"
STORE_DIR = "store.lance"
_FIELDS = tuple(f.name for f in _dataclass_fields(Record))
_WHERE_COLUMNS = ("kind", "source", "book", "heading")
log = logging.getLogger("ragstore")


def _build_where(filters: dict | None) -> str | None:
    """Whitelisted-column filters -> LanceDB where clause.

    Values may be a str (=) or a list/tuple (IN). Single quotes are
    escaped by doubling; unknown columns raise ValueError.
    """
    if not filters:
        return None
    parts = []
    for col, val in filters.items():
        if col not in _WHERE_COLUMNS:
            raise ValueError(f"filter column not allowed: {col}")
        if isinstance(val, (list, tuple)):
            vals = ", ".join(
                "'" + str(v).replace("'", "''") + "'" for v in val)
            parts.append(f"{col} IN ({vals})")
        else:
            esc = str(val).replace("'", "''")
            parts.append(f"{col} = '{esc}'")
    return " AND ".join(parts)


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

    @staticmethod
    def _has_fts(table) -> bool:
        """True if an index covers the text column (FTS/INVERTED)."""
        try:
            for idx in table.list_indices():
                cols = list(getattr(idx, "columns", []) or [])
                itype = str(getattr(idx, "index_type", "")).upper()
                if "text" in cols and ("FTS" in itype or "INVERTED" in itype):
                    return True
        except Exception:
            return False
        return False

    @staticmethod
    def _check_dim(table, vec) -> None:
        """Raise EmbeddingDimensionError unless len(vec) matches the store."""
        try:
            field = table.schema.field("vector")
            expected = field.type.list_size
        except Exception:
            return  # schema introspection unavailable; skip the guard
        if expected and len(vec) != expected:
            raise EmbeddingDimensionError(expected=expected, actual=len(vec))

    def search(self, query: str, k: int = 8, filters: dict | None = None,
               embedder=None) -> list[Record]:
        """Search one store.

        Ladder: no embedder -> lexical FTS (StoreError if no index);
        embedder + FTS index -> hybrid (RRF), falling back to vector when
        the store rejects full-text queries; embedder without index ->
        vector. Filter columns are whitelisted (see _build_where).
        """
        table = self._table()
        if table is None:
            return []
        where = _build_where(filters)  # may raise ValueError
        if embedder is None:
            if not self._has_fts(table):
                raise StoreError(
                    "store has no full-text index; pass an embedder=... "
                    "or rebuild the store with one")
            q = table.search(query).limit(k)
            if where:
                q = q.where(where)
            return [_row_to_record(r) for r in q.to_list()]

        vec = embedder.embed([query])[0]
        self._check_dim(table, vec)
        if self._has_fts(table):
            q = table.search(query_type="hybrid").vector(vec).text(query).limit(k)
            if where:
                q = q.where(where)
            try:
                return [_row_to_record(r) for r in q.to_list()]
            except Exception as exc:
                msg = str(exc).lower()
                if "full text" not in msg and "inverted" not in msg:
                    raise
                log.warning("hybrid search unavailable (%s); "
                            "falling back to vector search", exc)
        q = table.search(vec).limit(k)
        if where:
            q = q.where(where)
        return [_row_to_record(r) for r in q.to_list()]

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