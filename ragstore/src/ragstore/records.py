"""Consumer-facing record types.

Deliberately standalone: ragstore never imports ragpipeline at runtime,
so these mirror the store schema by field name, not by shared code.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Record:
    chunk_id: str
    book: str = ""
    text: str = ""
    kind: str = ""
    score: float = 0.0
    summary: str = ""
    page_start: int | None = None
    page_end: int | None = None
    heading: str = ""
    figure_id: str | None = None
    source: str = ""
    source_url: str | None = None
    collected_at: str | None = None
    parent_text: str = ""
    fixes_count: int = 0


@dataclass
class Figure:
    figure_id: str
    image_path: Path
    caption: str = ""
    context: str = ""
    page_no: int | None = None
