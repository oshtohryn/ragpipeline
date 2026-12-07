"""Dataclasses shared across pipeline stages."""
from dataclasses import dataclass


@dataclass
class Page:
    page_no: int
    text: str
    headings: list[str]
    sparse: bool


@dataclass
class Figure:
    figure_id: str
    image_path: str
    caption: str
    context: str
    page_no: int


@dataclass
class Chunk:
    chunk_id: str
    book: str
    text: str
    page_start: int
    page_end: int
    heading: str


@dataclass
class Classification:
    """kind is one of: argument | quote | concept | figure | filler"""

    chunk_id: str
    kind: str
    score: float
    summary: str


@dataclass
class Record:
    chunk_id: str
    book: str
    text: str
    kind: str
    score: float
    summary: str
    page_start: int
    page_end: int
    heading: str
    figure_id: str | None