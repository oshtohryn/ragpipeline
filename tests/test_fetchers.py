import json

from ragpipeline.fetchers.url import fetch_url
from ragpipeline.fetchers.reddit import fetch_reddit
from ragpipeline.fetchers.sitemap import crawl_site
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


def _reddit_listing(posts):
    return FakeResponse(200, json_data={
        "data": {"children": [
            {"kind": "t3", "data": p} for p in posts]}
    })


def _reddit_comments(post_id, comments):
    return FakeResponse(200, json_data=[
        {"kind": "t3", "data": {"children": [{"kind": "t1", "data": c}
                                              for c in comments]}},
        {"kind": "t1", "data": {"children": []}},
    ])


def test_fetch_reddit_builds_documents():
    posts = [
        {"id": "a1", "title": "Best way to learn RF?",
         "selftext": "I want to understand transmission lines better.",
         "permalink": "/r/EngineeringStudents/comments/a1/"},
        {"id": "a2", "title": "How important is math for EE?",
         "selftext": "Do I really need complex analysis?",
         "permalink": "/r/EngineeringStudents/comments/a2/"},
    ]

    def route(url):
        if url.endswith(".json") and "comments" not in url:
            return _reddit_listing(posts)
        if "a1" in url:
            return _reddit_comments("a1", [
                {"body": "Start with foundations: Maxwell, then transmission "
                         "lines. Practice with simulators like QUCS.",
                 "author": "rf_guru", "score": 42},
                {"body": "Also buy an used nanoVNA, hands on beats theory.",
                 "author": "practical_person", "score": 10},
            ])
        return _reddit_comments("a2", [
            {"body": "Math matters but you can learn it applied.",
             "author": "mathprof", "score": 25},
        ])

    http = FakeHTTP(routes={"https://old.reddit.com": route})
    docs = fetch_reddit("EngineeringStudents", limit=2, http=http)
    assert len(docs) == 2
    assert docs[0].source == "reddit-r-engineeringstudents"
    assert "Maxwell" in docs[0].text
    assert "nanoVNA" in docs[0].text
    assert docs[0].url.startswith("https://old.reddit.com/r/EngineeringStudents")
    assert docs[0].title == "Best way to learn RF?"
    # selftext-only posts still produce a doc
    assert "complex analysis" in docs[1].text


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

def test_fetch_reddit_pullpush_fallback():
    # official endpoint blocked (403), PullPush archive serves the posts
    def route(url):
        if "pullpush" in url:
            return FakeResponse(200, json_data={
                "data": [
                    {"id": "p0", "title": "[ Removed by moderator ]",
                     "selftext": "", "permalink": "/r/x/comments/p0/"},
                    {"id": "p1", "title": "Archive post one",
                     "selftext": "body one with enough content to pass "
                                 "the trivial-post filter", 
                     "permalink": "/r/x/comments/p1/"},
                    {"id": "p2", "title": "Archive post two",
                     "selftext": "another body long enough to be kept "
                                 "by the length filter here",
                     "permalink": "/r/x/comments/p2/"},
                ], "metadata": {}, "error": None})
        return FakeResponse(403, "blocked")

    http = FakeHTTP(routes={"https": route})
    docs = fetch_reddit("x", limit=5, http=http, delay=0)
    # removed-by-mod post and trivial posts are filtered out
    assert len(docs) == 2
    assert docs[0].title == "Archive post one"
    assert "body one" in docs[0].text
    assert docs[0].url == "https://www.reddit.com/r/x/comments/p1/"
    assert docs[0].source == "reddit-r-x"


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


def test_get_json_retries_on_5xx(monkeypatch):
    # PullPush intermittently 500s under load; must retry, not raise
    from ragpipeline.fetchers import reddit as reddit_mod
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = []

    def route(url):
        calls.append(url)
        if len(calls) < 3:
            return FakeResponse(500, "")
        return FakeResponse(200, json_data={"data": [{"id": "x"}]})

    http = FakeHTTP(routes={"https": route})
    out = reddit_mod._get_json(http, "https://api.pullpush.io/x", {})
    assert out == {"data": [{"id": "x"}]}
    assert len(calls) == 3


def test_fetch_reddit_pullpush_merge_retries(monkeypatch):
    # PullPush replicas return wildly varying page sizes per request
    # (10 vs 50 vs 100, verified live) — fetch must merge batches by id
    # across attempts until `limit` posts are collected
    from ragpipeline.fetchers import reddit as reddit_mod
    monkeypatch.setattr("time.sleep", lambda s: None)

    def post(pid):
        return {"id": pid, "title": f"Thread about RF matching networks {pid}",
                "selftext": "Some substantive discussion of S-parameters "
                            "and matching networks in amplifier design.",
                "permalink": f"/r/test/{pid}", "score": 10}

    batches = [[post("a"), post("b")], [post("b"), post("c")],
               [post("c"), post("d")]]
    calls = []

    def route(url):
        calls.append(url)
        batch = batches[min(len(calls) - 1, len(batches) - 1)]
        return FakeResponse(200, json_data={"data": batch})

    http = FakeHTTP(routes={"https": route})
    docs = reddit_mod.fetch_reddit(
        "test", limit=4, http=http, delay=0,
        # skip the official-API path: make it fail fast
    ) if False else reddit_mod._fetch_reddit_pullpush(http, "test", 4,
                                                      "top", "reddit-r-test",
                                                      0)
    ids = [d.doc_id for d in docs]
    assert ids == ["reddit-a", "reddit-b", "reddit-c", "reddit-d"]


def test_fetch_reddit_pullpush_fresh_connection_per_attempt(monkeypatch):
    # PullPush pins partial results to keep-alive connections (verified
    # live: same URL, persistent client -> 10 posts, fresh -> 50), so a
    # real httpx.Client must be recreated per merge attempt
    import httpx
    from ragpipeline.fetchers import reddit as reddit_mod
    monkeypatch.setattr("time.sleep", lambda s: None)

    def post(pid):
        return {"id": pid,
                "title": f"Thread about RF matching networks number {pid}",
                "selftext": "Some substantive discussion of S-parameters "
                            "and matching networks in amplifier design.",
                "permalink": f"/r/test/{pid}", "score": 10}

    state = {"n": 0}
    ten = [post(f"x{i}") for i in range(10)]
    five = [post(f"y{i}") for i in range(5)]

    def route(request):
        state["n"] += 1
        batch = ten if state["n"] == 1 else five
        return httpx.Response(200, json={"data": batch})

    made = []
    real_client_cls = httpx.Client

    class CountingClient(httpx.Client):
        def __init__(self, **kw):
            made.append(kw)
            kw.setdefault("transport", httpx.MockTransport(route))
            super().__init__(**kw)

    monkeypatch.setattr(httpx, "Client", CountingClient)
    client = CountingClient()
    docs = reddit_mod._fetch_reddit_pullpush(client, "test", 12, "top",
                                             "reddit-r-test", 0)
    ids = [d.doc_id for d in docs]
    assert len(ids) == 12  # merged 10+5=15, capped at limit=12
    assert len(made) >= 2  # fresh client per retry attempt
    client.close()


def test_get_json_omits_empty_params():
    # httpx client.get(params={}) makes PullPush serve 10 instead of 50
    # posts (verified live 2026-12-09) — empty params must not be sent
    from ragpipeline.fetchers import reddit as reddit_mod
    captured = {}

    class Spy:
        def get(self, url, **kw):
            captured.update(kw)
            return FakeResponse(200, json_data={"data": []})

    out = reddit_mod._get_json(Spy(), "https://api.pullpush.io/x", {})
    assert out == {"data": []}
    assert "params" not in captured


def test_fetch_reddit_populates_rich_fields():
    # PullPush/official posts carry author/created_utc/link_flair_text —
    # the Documents must expose them so records get real attribution
    EPOCH = 1709251200  # 2024-03-01
    fields = {"author": "rf_guru", "created_utc": EPOCH,
              "link_flair_text": "Careers"}
    post = {"id": "p1", "title": "Archive post one",
            "selftext": "body one with enough content to pass "
                        "the trivial-post filter",
            "permalink": "/r/x/comments/p1/", **fields}

    # official path
    posts = [dict(post)]

    def official(url):
        if url.endswith(".json") and "comments" not in url:
            return _reddit_listing(posts)
        return _reddit_comments("p1", [])

    http = FakeHTTP(routes={"https://old.reddit.com": official})
    docs = fetch_reddit("x", limit=5, http=http, delay=0)
    assert len(docs) == 1
    d = docs[0]
    assert d.author == "rf_guru"
    assert d.posted_at == "2024-03-01"
    assert d.tags == ["Careers"]
    assert d.thread_id == "p1"
    assert d.parent_id == ""

    # pullpush fallback path
    def route(url):
        if "pullpush" in url:
            return FakeResponse(200, json_data={
                "data": [post], "metadata": {}, "error": None})
        return FakeResponse(403, "blocked")

    http = FakeHTTP(routes={"https": route})
    docs = fetch_reddit("x", limit=5, http=http, delay=0)
    d = docs[0]
    assert d.author == "rf_guru"
    assert d.posted_at == "2024-03-01"
    assert d.tags == ["Careers"]
    assert d.thread_id == "p1"
