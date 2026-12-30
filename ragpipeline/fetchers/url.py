"""Fetchers for single web pages and local files."""
from ragpipeline.fetchers._common import _get_capped, _http_client, _now
from ragpipeline.guardrails import GuardrailError
from ragpipeline.models import Document
from ragpipeline.utils import slugify

# local files we can actually read as text; anything else is rejected
# before a single byte reaches the store
TEXT_SUFFIXES = (".txt", ".md", ".html", ".htm")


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


def _read_local_text(p):
    """Read a local file as text, rejecting directories and binaries.

    `ingest-file` is exempt from the web quality filters, so nothing
    downstream would catch binary junk: without this, a PDF read as
    utf-8 lands 30M chars of `%PDF-1.4` in the gold store with exit 0.
    """
    if p.is_dir():
        raise GuardrailError(f"{p} is a directory — pass a single file")
    if not p.is_file():
        raise GuardrailError(f"not a regular file: {p}")
    suffix = p.suffix.lower()
    if suffix not in TEXT_SUFFIXES:
        hint = ("PDFs go through `ragpipeline ingest <file.pdf>`"
                if suffix == ".pdf" else
                f"supported local types: {' '.join(TEXT_SUFFIXES)}")
        raise GuardrailError(
            f"{p.name}: unsupported file type {suffix or '(none)'} — {hint}")
    raw = p.read_bytes()
    if b"\x00" in raw[:8192]:
        raise GuardrailError(
            f"{p.name}: binary content, not text — check the extension "
            f"(PDFs go through `ragpipeline ingest <file.pdf>`)")
    return raw.decode("utf-8", errors="replace")


def fetch_file(path) -> Document:
    """Read a local .txt/.md/.html file into a Document."""
    from pathlib import Path

    p = Path(path)
    raw = _read_local_text(p)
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
    client = _http_client(http, url=url)
    log.info("fetching %s", url)
    try:
        resp = _get_capped(client, url)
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
