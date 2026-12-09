"""Figure extraction: embedded images paired with captions and context."""
import hashlib
import re
from pathlib import Path

import pymupdf

from ragpipeline.models import Figure, Page

CAPTION_RE = re.compile(r"(?i)^(?:fig\.?|figure)\s*[\d.\-]+\s*[:.]?\s*(.+)$")
MIN_DIM = 100
MIN_ASPECT = 0.3
MAX_ASPECT = 3.5
CONTEXT_CHARS = 300


def _caption_for(page_text: str) -> tuple[str, int]:
    """Return (caption_text, index_in_page_text) of first caption line."""
    for i, line in enumerate(page_text.splitlines()):
        m = CAPTION_RE.match(line.strip())
        if m:
            text = m.group(1).strip()
            # reject captions with no real content (e.g. a stray "FIG. 1-1.")
            if any(c.isalnum() for c in text):
                return text, i
    return "", -1


def extract_figures(pdf_path: Path, book: str, out_dir: Path,
                    pages: list[Page], progress=None) -> list[Figure]:
    doc = pymupdf.open(pdf_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    page_map = {p.page_no: p for p in pages}
    figures: list[Figure] = []
    seen_hashes: set[str] = set()
    total = doc.page_count

    for i, page in enumerate(doc):
        for img in page.get_images(full=True):
            xref = img[0]
            try:
                info = doc.extract_image(xref)
            except Exception:
                continue
            w, h = info["width"], info["height"]
            if w < MIN_DIM or h < MIN_DIM:
                continue
            aspect = w / h
            if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
                continue
            # dedup by content: same image object may carry different xrefs
            # per page in some producers; identical bytes are one figure
            digest = hashlib.sha1(info["image"]).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

            page_no = i + 1
            page_text = page_map[page_no].text if page_no in page_map else page.get_text("text")
            caption, line_idx = _caption_for(page_text)
            if line_idx >= 0:
                lines = page_text.splitlines()
                start = max(0, line_idx - 2)
                context = " ".join(lines[start:line_idx + 3])[:CONTEXT_CHARS]
            else:
                context = page_text.strip()[:CONTEXT_CHARS]

            figure_id = f"{book}-fig{page_no:04d}-{digest[:8]}"
            image_path = out_dir / f"{figure_id}.png"
            image_path.write_bytes(info["image"])
            figures.append(Figure(
                figure_id=figure_id,
                image_path=str(image_path),
                caption=caption,
                context=context,
                page_no=page_no,
            ))
        if progress:
            progress(i + 1, total)
    doc.close()
    return figures
