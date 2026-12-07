"""Synthetic PDF builders for tests (no real book needed)."""
import pymupdf


def make_pdf(path, pages):
    """pages: list of dicts with optional keys:
    text (str), image (bool -> insert a 200x200 red rect image),
    caption (str line)."""
    doc = pymupdf.open()
    for spec in pages:
        page = doc.new_page()
        if spec.get("image"):
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200))
            pix.set_rect(pymupdf.IRect(0, 0, 200, 200), (200, 30, 30))
            page.insert_image(pymupdf.Rect(50, 50, 250, 250), pixmap=pix)
        y = 60
        for line in spec.get("text", "").split("\n"):
            if line:
                page.insert_text((72, y), line, fontsize=11)
                y += 16
        if spec.get("caption"):
            page.insert_text((72, y + 10), spec["caption"], fontsize=10)
    doc.save(path)
    doc.close()
    return path