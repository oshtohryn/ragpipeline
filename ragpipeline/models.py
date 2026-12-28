"""Dataclasses shared across pipeline stages."""
from dataclasses import dataclass, field


@dataclass
class Page:
    page_no: int
    text: str
    headings: list[str]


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
    parent_id: str = ""
    parent_text: str = ""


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
    source: str = ""
    source_url: str | None = None
    collected_at: str | None = None
    title: str = ""
    author: str = ""
    posted_at: str = ""
    tags: list[str] = field(default_factory=list)
    thread_id: str = ""
    parent_id: str = ""
    parent_text: str = ""
    fixes_count: int = 0
    language: str = ""


@dataclass
class VideoMeta:
    """Metadata for one YouTube video, resolved before transcript fetch."""
    video_id: str
    title: str
    url: str
    author: str = ""
    posted_at: str = ""
    description: str = ""


@dataclass
class Document:
    """A fetched web/text source, ready for chunking.

    `text` is the extracted main content; `url` is None for local files.
    """

    doc_id: str
    source: str          # e.g. "example-com", "youtube-abc123"
    title: str
    text: str
    url: str | None = None
    collected_at: str = ""
    author: str = ""
    posted_at: str = ""
    tags: list[str] = field(default_factory=list)
    thread_id: str = ""
    parent_id: str = ""
    language: str = ""
    chunk_hint: str = "auto"  # "auto" | "transcript"
    fixes_count: int = 0      # proofread fixes applied by the verify pass
    images: list = field(default_factory=list)  # list[Figure]

    def __post_init__(self):
        if self.images is None:  # tolerate explicit images=None callers
            self.images = []
