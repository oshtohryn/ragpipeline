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

    # markdown output keeps ATX headings (#, ##) so chunk_document can
    # build heading paths. Caveat: trafilatura 2.4 only emits markers for
    # <article>/<main> content; bare-body pages degrade to plain text
    # (chunk_document then falls back to title-only headings). The bs4
    # fallback below stays plain text.
    text = trafilatura.extract(html, output_format="markdown",
                               include_comments=False, include_tables=True)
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


def fetch_url(url: str, source: str, http=None, bronze_root=None) -> Document:
    """Fetch a single page and extract its main content.

    bronze_root: if given (a medallion source root), the raw HTML is
    snapshotted under bronze/ for reproducibility.
    """
    import logging
    log = logging.getLogger("ragpipeline.fetch")
    client = _http_client(http)
    log.info("fetching %s", url)
    try:
        resp = client.get(url)
    except Exception as e:
        raise RuntimeError(f"fetch error for {url}: {e}") from e
    if resp.status_code != 200:
        raise RuntimeError(f"fetch failed {resp.status_code}: {url}")
    if bronze_root is not None:
        from ragpipeline.medallion import bronze_path
        bronze_path(bronze_root, "fetch", url, resp.text)
        log.debug("bronze snapshot written for %s", url)
    title, text = extract_html(resp.text)
    if not text:
        raise RuntimeError(f"no extractable content: {url}")
    log.info("fetched %s: %d chars extracted", url, len(text))
    return Document(
        doc_id=slugify(url),
        source=source,
        title=title or url,
        text=text,
        url=url,
        collected_at=_now(),
    )
