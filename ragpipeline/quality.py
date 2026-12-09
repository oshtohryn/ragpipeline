"""Quality filters for scraped content: hashing, language, doc filtering.

Book PDFs bypass these (run_ingest); web/text sources (url, crawl, reddit,
SE, YouTube) pass through filter_documents before chunking.
"""
import hashlib
import re

from ragpipeline.models import Document


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace — dedup-stable form of a text."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def content_hash(text: str) -> str:
    """SHA-256 hex digest of the normalized text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


_DETECTOR = None


def _detector():
    """Lazily-built lingua detector (all languages; built once per
    process — a few seconds, amortized over a whole ingest run)."""
    global _DETECTOR
    if _DETECTOR is None:
        from lingua import LanguageDetectorBuilder
        _DETECTOR = LanguageDetectorBuilder.from_all_languages().build()
    return _DETECTOR


def detect_language(text: str) -> str:
    """ISO 639-1 code for the first ~1000 chars; "und" when unsure."""
    lang = _detector().detect_language_of(text[:1000])
    if lang is None:
        return "und"
    iso = lang.iso_code_639_1
    return iso.name.lower() if iso is not None else "und"


def filter_documents(docs: list[Document], min_chars: int,
                     languages: list[str] | None) -> tuple[list[Document],
                                                           list[tuple[str, str]]]:
    """Drop thin/non-English documents; set `doc.language` on kept docs.

    Returns (kept, [(doc_id, reason)]). Reasons: "too short" or
    "language:<code>". `languages=None` disables the language check.
    Length is checked first; language only for length-qualified docs.
    """
    kept: list[Document] = []
    drops: list[tuple[str, str]] = []
    for doc in docs:
        body = (doc.text or "").strip()
        if len(body) < min_chars:
            drops.append((doc.doc_id, "too short"))
            continue
        lang = detect_language(body)
        if languages is not None and lang not in languages:
            drops.append((doc.doc_id, f"language:{lang}"))
            continue
        doc.language = lang
        kept.append(doc)
    return kept, drops
