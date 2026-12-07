"""Shared fetcher helpers."""
import re
from datetime import datetime, timezone
from urllib.parse import urlparse

from ragpipeline.models import Document
from ragpipeline.utils import slugify


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _http_client(http=None):
    if http is not None:
        return http
    import httpx
    return httpx.Client(follow_redirects=True, verify=False,
                        headers={"User-Agent": "ragpipeline/0.2 (local research)"})


def extract_html(html: str) -> tuple[str, str]:
    """Return (title, main_text) from an HTML page."""
    import trafilatura

    text = trafilatura.extract(html, include_comments=False,
                               include_tables=True)
    title = trafilatura.extract(html, output_format="txt",
                                include_comments=False) or ""
    if not text:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        title = soup.title.get_text(strip=True) if soup.title else ""
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text("\n", strip=True)
    else:
        title = title.split("\n", 1)[0].strip() if title else ""
    return title, (text or "").strip()


def fetch_file(path) -> Document:
    """Read a local .txt/.md/.html file into a Document."""
    from pathlib import Path

    p = Path(path)
    raw = p.read_text(encoding="utf-8", errors="replace")
    if p.suffix.lower() in (".html", ".htm"):
        title, text = extract_html(raw)
    else:
        title, text = "", raw.strip()
    if not text:
        raise RuntimeError(f"no content in {p}")
    return Document(
        doc_id=slugify(p.stem),
        source=slugify(p.stem),
        title=title or p.stem,
        text=text,
        url=None,
        collected_at=_now(),
    )


def fetch_url(url: str, source: str, http=None) -> Document:
    """Fetch a single page and extract its main content."""
    client = _http_client(http)
    resp = client.get(url)
    if resp.status_code != 200:
        raise RuntimeError(f"fetch failed {resp.status_code}: {url}")
    title, text = extract_html(resp.text)
    if not text:
        raise RuntimeError(f"no extractable content: {url}")
    return Document(
        doc_id=slugify(url),
        source=source,
        title=title or url,
        text=text,
        url=url,
        collected_at=_now(),
    )
