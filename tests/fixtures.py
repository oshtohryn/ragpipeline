"""Synthetic PDF builders for tests (no real book needed)."""
import pymupdf


def _pix(size, color=(200, 30, 30)):
    w, h = size
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, w, h))
    pix.set_rect(pymupdf.IRect(0, 0, w, h), color)
    return pix


def make_pdf(path, pages):
    """pages: list of dicts with optional keys:
    text (str), image (bool -> insert a size-sized image),
    image_size (tuple, default (200,200)), image_color (tuple),
    caption (str line), image_on (list of page indices -> identical image
    bytes placed on those pages, for content-dedup tests)."""
    doc = pymupdf.open()
    for spec in pages:
        doc.new_page()
    for idx, spec in enumerate(pages):
        page = doc[idx]
        size = spec.get("image_size", (200, 200))
        color = spec.get("image_color", (200, 30, 30))
        if spec.get("image"):
            page.insert_image(pymupdf.Rect(50, 50, 50 + size[0], 50 + size[1]),
                              pixmap=_pix(size, color))
        y = 60
        for line in spec.get("text", "").split("\n"):
            if line:
                page.insert_text((72, y), line, fontsize=11)
                y += 16
        if spec.get("caption"):
            page.insert_text((72, y + 10), spec["caption"], fontsize=10)
    for idx, spec in enumerate(pages):
        for target in spec.get("image_on", []):
            size = spec.get("image_size", (200, 200))
            color = spec.get("image_color", (200, 30, 30))
            doc[target].insert_image(
                pymupdf.Rect(50, 50, 50 + size[0], 50 + size[1]),
                pixmap=_pix(size, color))
    doc.save(path)
    doc.close()
    return path
