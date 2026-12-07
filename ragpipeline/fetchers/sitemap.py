"""Bounded site crawl: sitemap.xml first, else same-host BFS."""
import re
import time
from urllib.parse import urljoin, urlparse

from ragpipeline.fetchers._common import _http_client
from ragpipeline.fetchers.url import fetch_url
from ragpipeline.models import Document

_ASSET_EXT = re.compile(
    r"\.(png|jpe?g|gif|svg|css|js|ico|woff2?|ttf|eot|mp4|webm|zip|pdf)(\?|$)",
    re.I)


def crawl_site(root_url: str, source: str, max_pages: int = 50,
               delay: float = 1.5, http=None) -> list[Document]:
    client = _http_client(http)
    host = urlparse(root_url).netloc
    urls: list[str] = []

    # 1. try sitemap.xml
    sm = client.get(urljoin(root_url, "sitemap.xml"))
    if sm.status_code == 200 and ("<urlset" in sm.text
                                  or "<sitemapindex" in sm.text):
        urls = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", sm.text)
        urls = [u for u in urls if urlparse(u).netloc == host]

    # 2. fallback: BFS from root, same host, skip assets
    if not urls:
        seen = {root_url}
        queue = [root_url]
        while queue and len(urls) < max_pages:
            u = queue.pop(0)
            resp = client.get(u)
            if resp.status_code != 200:
                continue
            urls.append(u)
            if _ASSET_EXT.search(u):
                continue
            for href in re.findall(r'href=["\']([^"\'#]+)', resp.text):
                abs_u = urljoin(u, href)
                p = urlparse(abs_u)
                if p.netloc != host or p.scheme not in ("http", "https"):
                    continue
                if abs_u in seen or _ASSET_EXT.search(abs_u):
                    continue
                seen.add(abs_u)
                queue.append(abs_u)
                if len(seen) >= max_pages * 3:
                    break
            time.sleep(delay)

    docs = []
    for u in urls[:max_pages]:
        try:
            docs.append(fetch_url(u, source=source, http=http))
        except RuntimeError:
            continue
        time.sleep(delay)
    return docs
