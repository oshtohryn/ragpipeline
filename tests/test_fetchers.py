
from ragpipeline.fetchers.sitemap import crawl_site
from ragpipeline.fetchers.url import fetch_url
from tests.fetchers_helpers import ARTICLE_HTML, FakeHTTP, FakeResponse


def test_fetch_url_extracts_main_content():
    http = FakeHTTP(routes={"https://example.com/post": FakeResponse(
        200, ARTICLE_HTML, url="https://example.com/post")})
    doc = fetch_url("https://example.com/post", source="example-com",
                   http=http)
    assert doc.title.lower().startswith("skin depth")
    assert "37 percent" in doc.text
    assert "menu junk" not in doc.text
    assert "copyright junk" not in doc.text
    assert doc.url == "https://example.com/post"
    assert doc.source == "example-com"
    assert doc.collected_at  # timestamp set


def test_fetch_url_failure_raises():
    http = FakeHTTP(default=FakeResponse(404, "nope"))
    try:
        fetch_url("https://example.com/missing", source="x", http=http)
        assert False, "should raise"
    except RuntimeError:
        pass


def test_crawl_site_respects_max_pages_and_sitemap():
    sitemap = FakeResponse(200, """<?xml version="1.0"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://site.example/a</loc></url>
      <url><loc>https://site.example/b</loc></url>
      <url><loc>https://other.example/c</loc></url>
    </urlset>""")
    pages = {
        "https://site.example/a": FakeResponse(200, ARTICLE_HTML),
        "https://site.example/b": FakeResponse(200, ARTICLE_HTML.replace(
            "Skin depth in conductors", "Another article about grounding")),
    }

    def route(url):
        if url.endswith("sitemap.xml"):
            return sitemap
        if url.endswith("robots.txt"):
            return FakeResponse(404, "")
        return pages.get(url, FakeResponse(404, ""))

    http = FakeHTTP(routes={"https": route})
    docs = crawl_site("https://site.example/", source="site-example",
                      max_pages=5, http=http)
    # only same-host sitemap urls fetched
    urls_fetched = [u for _, u in http.requests]
    assert all("other.example" not in u for u in urls_fetched)
    assert len(docs) == 2
    assert all(d.source == "site-example" for d in docs)


def test_crawl_site_max_pages_caps_requests():
    def route(url):
        if url.endswith("sitemap.xml") or url.endswith("robots.txt"):
            return FakeResponse(404, "")
        return FakeResponse(200, ARTICLE_HTML)

    http = FakeHTTP(routes={"https": route})
    docs = crawl_site("https://site.example/", source="s", max_pages=2,
                      http=http, delay=0)
    assert len(docs) <= 2

def test_fetch_url_writes_bronze_snapshot(tmp_path):
    from ragpipeline.fetchers.url import fetch_url
    from ragpipeline.medallion import ensure_layout
    root = ensure_layout(tmp_path / "src")
    http = FakeHTTP(routes={
        "https://example.com": FakeResponse(
            200, ARTICLE_HTML)})
    doc = fetch_url("https://example.com/page", source="src", http=http,
                    bronze_root=root)
    assert doc.text  # extracted fine
    bronze_files = list((tmp_path / "src" / "bronze").rglob("*.raw"))
    assert len(bronze_files) == 1
    assert "Skin depth" in bronze_files[0].read_text(encoding="utf-8")


def test_extract_html_markdown_headings():
    from ragpipeline.fetchers.url import extract_html
    # trafilatura 2.4 keeps markdown heading markers for <article>/<main>
    # content (our real-world fixture shape); bare-body pages lose them
    html = ("<html><head><title>T</title></head><body><article>"
            "<h1>Skin depth</h1>"
            "<p>Current crowds near the surface.</p><h2>Causes</h2>"
            "<p>Frequency and permeability.</p></article></body></html>")
    title, text = extract_html(html)
    # trafilatura prefers the page H1 over <title> (pre-existing behavior)
    assert title.lower().startswith("skin depth")
    assert "#" in text  # markdown heading marker survived
    assert "Current crowds" in text


def test_extract_html_bs4_fallback_still_plain():
    # script-only page: trafilatura returns None -> bs4 fallback (no markdown)
    from ragpipeline.fetchers.url import extract_html
    html = "<html><head><title>Junk</title></head><body><script>var x=1;</script></body></html>"
    title, text = extract_html(html)
    assert title == "Junk"  # title from bs4 fallback
    assert "#" not in text


def test_crawl_site_expands_sitemap_index():
    # a <sitemapindex> lists child sitemaps, not pages: the crawler must
    # descend into them and use their <loc> page URLs (microwaves101 case)
    index = FakeResponse(200, """<?xml version="1.0"?>
    <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <sitemap><loc>https://site.example/sitemap/encyclopedias</loc></sitemap>
      <sitemap><loc>https://other.example/sitemap/general</loc></sitemap>
    </sitemapindex>""")
    child = FakeResponse(200, """<?xml version="1.0"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://site.example/p1</loc></url>
      <url><loc>https://site.example/p2</loc></url>
    </urlset>""")

    def route(url):
        if url.endswith("sitemap.xml"):
            return index
        if "sitemap/" in url:
            return child
        if url.endswith("robots.txt"):
            return FakeResponse(404, "")
        return FakeResponse(200, ARTICLE_HTML)

    http = FakeHTTP(routes={"https": route})
    docs = crawl_site("https://site.example/", source="s", max_pages=5,
                      delay=0, http=http)
    fetched = [u for _, u in http.requests]
    assert "https://site.example/p1" in fetched
    assert "https://site.example/p2" in fetched
    # child sitemap locs are plumbing, not documents
    assert len(docs) == 2
    assert {d.doc_id for d in docs} == {
        "https-site-example-p1", "https-site-example-p2"}




def test_fetch_youtube_stt_path():
    """With stt_model set, segments come from whisper over downloaded
    audio instead of captions — the injectable keeps tests offline."""
    from ragpipeline.fetchers.youtube import fetch_youtube
    from ragpipeline.models import VideoMeta

    meta = VideoMeta(video_id="abc", title="t", url="https://youtu.be/abc")
    docs = fetch_youtube(targets=["x"], lister=lambda t, m: [meta],
                         stt_model="small",
                         stt=lambda url, model: [(0, "привіт")])
    assert "[00:00] привіт" in docs[0].text


# --- fetch_file: local files must be text, or fail loudly ---------------

def test_fetch_file_reads_markdown(tmp_path):
    from ragpipeline.fetchers.url import fetch_file
    p = tmp_path / "notes.md"
    p.write_text("# Gain staging\n\nBudget the front end before output "
                 "swing; every stage dominates the noise figure.",
                 encoding="utf-8")
    doc = fetch_file(p)
    assert doc.title == "notes"
    assert "front end" in doc.text
    assert doc.url is None


def test_fetch_file_rejects_pdf_with_pointer_to_ingest(tmp_path):
    """A PDF read as utf-8 used to land 30M chars of %PDF bytes in the
    store with exit 0 — ingest-file is exempt from quality filters."""
    import pytest

    from ragpipeline.fetchers.url import fetch_file
    from ragpipeline.guardrails import GuardrailError
    from tests.fixtures import make_pdf
    pdf = make_pdf(tmp_path / "book.pdf",
                   [{"text": "Skin depth matters for RF losses in every "
                             "layout at high frequencies."}])
    with pytest.raises(GuardrailError) as ei:
        fetch_file(pdf)
    assert "ingest" in str(ei.value)


def test_fetch_file_rejects_binary_despite_text_extension(tmp_path):
    import pytest

    from ragpipeline.fetchers.url import fetch_file
    from ragpipeline.guardrails import GuardrailError
    p = tmp_path / "mislabelled.txt"
    p.write_bytes(b"%PDF-1.7\x00\x01\x02 not really text at all")
    with pytest.raises(GuardrailError) as ei:
        fetch_file(p)
    assert "binary" in str(ei.value)


def test_fetch_file_rejects_directory(tmp_path):
    import pytest

    from ragpipeline.fetchers.url import fetch_file
    from ragpipeline.guardrails import GuardrailError
    with pytest.raises(GuardrailError) as ei:
        fetch_file(tmp_path)
    assert "directory" in str(ei.value)


def test_fetch_file_rejects_unsupported_extension(tmp_path):
    import pytest

    from ragpipeline.fetchers.url import fetch_file
    from ragpipeline.guardrails import GuardrailError
    p = tmp_path / "sheet.xlsx"
    p.write_bytes(b"PK\x03\x04zip")
    with pytest.raises(GuardrailError) as ei:
        fetch_file(p)
    assert ".txt" in str(ei.value)  # message lists supported types


def test_fetch_file_missing_path_raises_guardrail(tmp_path):
    import pytest

    from ragpipeline.fetchers.url import fetch_file
    from ragpipeline.guardrails import GuardrailError
    with pytest.raises(GuardrailError):
        fetch_file(tmp_path / "nope.md")


def test_http_client_verify_scope(monkeypatch):
    """Public URLs keep TLS verification; only loopback/private hosts skip
    it (local-first dev servers). Injected http= clients bypass the policy."""
    import httpx

    from ragpipeline.fetchers import _common

    seen = {}

    class FakeClient:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(httpx, "Client", FakeClient)
    _common._http_client(url="https://example.com/page")
    assert seen["verify"] is True
    seen.clear()
    _common._http_client(url="http://127.0.0.1:8080/x")
    assert seen["verify"] is False


def test_get_capped_ok_and_overflow():
    """_get_capped materialises a duck-typed response and raises when the
    body exceeds the cap — a hostile host cannot stream unbounded bytes."""
    from ragpipeline.fetchers._common import _get_capped
    from tests.fetchers_helpers import FakeHTTP, FakeResponse

    http = FakeHTTP(routes={"https://ok/page": FakeResponse(200, "hello body")})
    resp = _get_capped(http, "https://ok/page", max_bytes=100)
    assert resp.status_code == 200 and resp.text == "hello body"

    evil = FakeHTTP(routes={"https://evil/big": FakeResponse(200, "x" * 500)})
    try:
        _get_capped(evil, "https://evil/big", max_bytes=10)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "exceeds 10 bytes" in str(e)
