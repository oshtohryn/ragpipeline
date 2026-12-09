"""Medallion layout for one source: bronze (raw) / silver (processed) / gold (enriched)."""
import hashlib
import re
from pathlib import Path


def ensure_layout(root: Path) -> Path:
    """Create and return the medallion directory tree for a source."""
    root = Path(root)
    (root / "bronze").mkdir(parents=True, exist_ok=True)
    (root / "silver" / "stages").mkdir(parents=True, exist_ok=True)
    (root / "gold" / "figures").mkdir(parents=True, exist_ok=True)
    return root


def bronze_dir(root: Path) -> Path:
    return Path(root) / "bronze"


def silver_dir(root: Path) -> Path:
    return Path(root) / "silver"


def gold_dir(root: Path) -> Path:
    return Path(root) / "gold"


def silver_stages_dir(root: Path) -> Path:
    return Path(root) / "silver" / "stages"


def gold_store_path(root: Path) -> Path:
    return Path(root) / "gold" / "store.lance"


def gold_figures_dir(root: Path) -> Path:
    return Path(root) / "gold" / "figures"


def _safe(name: str, max_len: int = 80) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return (name[:max_len]) or "item"


def bronze_path(root: Path, stage: str, ref: str, content: str) -> Path:
    """Write a raw snapshot under bronze/ and return its path.

    `ref` is a URL, doc id, or file name; `stage` names the fetch step
    (e.g. "fetch", "reddit-listing"). Content is stored verbatim.
    """
    d = bronze_dir(root) / _safe(stage)
    d.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(ref.encode("utf-8")).hexdigest()[:10]
    p = d / f"{_safe(ref.rsplit('/', 1)[-1] or ref)}-{digest}.raw"
    p.write_text(content, encoding="utf-8")
    return p
