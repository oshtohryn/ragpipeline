"""Small shared helpers."""
import re
from pathlib import Path


def slugify(name: str) -> str:
    """'RF Circuit Design (2nd ed)!' -> 'rf-circuit-design-2nd-ed'"""
    name = name.lower()
    name = re.sub(r"[^a-z0-9]+", "-", name)
    return name.strip("-")


def book_dir(data_dir: Path, book: str) -> Path:
    d = Path(data_dir) / slugify(book)
    (d / "stages").mkdir(parents=True, exist_ok=True)
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d
