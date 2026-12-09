"""Parse stage: PDF -> list[Page] using PyMuPDF."""
from pathlib import Path

import pymupdf

from ragpipeline.models import Page

SPARSE_CHARS = 50
HEADING_MAX_LEN = 80


def _is_heading(line: str) -> bool:
    """A heading is a short line that is all-caps (letters present, no
    lowercase) or title-case-ish: short, no trailing sentence punctuation,
    and not itself a sentence fragment with a comma."""
    s = line.strip()
    if not s or len(s) > HEADING_MAX_LEN:
        return False
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    if s[-1] in ".,;:":
        return False
    if "," in s:
        return False
    if all(c.isupper() or not c.isalpha() for c in s):
        return True
    # title-case heuristic: first letter of every word uppercase (multi-word)
    words = s.split()
    if len(words) >= 2 and all(w[0].isupper() for w in words if w[0].isalpha()):
        return True
    return False


def parse_pdf(pdf_path: Path, progress=None) -> list[Page]:
    doc = pymupdf.open(pdf_path)
    pages: list[Page] = []
    total = doc.page_count
    for i, page in enumerate(doc):
        text = page.get_text("text")
        lines = text.splitlines()
        headings = [ln.strip() for ln in lines if _is_heading(ln)]
        pages.append(Page(
            page_no=i + 1,
            text=text,
            headings=headings,
            sparse=len(text.strip()) < SPARSE_CHARS,
        ))
        if progress:
            progress(i + 1, total)
    doc.close()
    return pages
