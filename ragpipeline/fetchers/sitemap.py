"""Bounded site crawl: sitemap.xml first, else same-host BFS."""
import logging
import re
import time
from urllib.parse import urljoin, urlparse

from ragpipeline.fetchers._common import _get_capped, _http_client
from ragpipeline.fetchers.url import fetch_url
from ragpipeline.models import Document

_ASSET_EXT = re.compile(
    r"\.(png|jpe?g|gif|svg|css|js|ico|woff2?|ttf|eot|mp4|webm|zip|pdf)(\?|$)",
    re.IGNORECASE)


def crawl_site(root_url: str, source: str, max_pages: int = 50,
               delay: float = 1.5, http=None, bronze_root=None) -> list[Document]:
    logging.getLogger("ragpipeline.fetch").info(
        "crawl start: %s (max %d pages)", root_url, max_pages)
    client = _http_client(http, url=root_url)
    host = urlparse(root_url).netloc
    urls: list[str] = []

    # 1. try sitemap.xml
    try:
        sm = _get_capped(client, urljoin(root_url, "sitemap.xml"))
        if sm.status_code == 200 and "<urlset" in sm.text:
            urls = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", sm.text)
            urls = [u for u in urls if urlparse(u).netloc == host]
            if urls:
                logging.getLogger("ragpipeline.fetch").info(
                    "sitemap: %d same-host urls", len(urls))
        elif sm.status_code == 200 and "<sitemapindex" in sm.text:
            # index of child sitemaps: descend and collect page locs
            log = logging.getLogger("ragpipeline.fetch")
            child_locs = [u for u in
                          re.findall(r"<loc>\s*([^<\s]+)\s*</loc>",
                                     sm.text)
                          if urlparse(u).netloc == host]
            for c in child_locs[:10]:
                try:
                    r2 = _get_capped(client, c)
                except Exception as e:
                    log.warning("child sitemap fetch error %s: %s", c, e)
                    continue
                if r2.status_code != 200:
                    continue
                locs = [u for u in
                        re.findall(r"<loc>\s*([^<\s]+)\s*</loc>",
                                   r2.text)
                        if urlparse(u).netloc == host]
                urls.extend(locs)
                log.info("sitemap index: %s gave %d urls", c, len(locs))
            if urls:
                log.info("sitemap index: %d same-host urls", len(urls))
    except Exception as e:
        logging.getLogger("ragpipeline.fetch").warning(
            "sitemap fetch failed (%s); falling back to BFS", e)

    # 2. fallback: BFS from root, same host, skip assets
    if not urls:
        seen = {root_url}
        queue = [root_url]
        while queue and len(urls) < max_pages:
            u = queue.pop(0)
            try:
                resp = _get_capped(client, u)
            except Exception as e:
                logging.getLogger("ragpipeline.fetch").warning(
                    "BFS fetch error %s: %s", u, e)
                continue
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
    targets = urls[:max_pages]
    log = logging.getLogger("ragpipeline.fetch")
    try:
        from tqdm import tqdm
        bar = tqdm(targets, desc=f"crawl {source}", unit="page")
    except ImportError:
        bar = targets
    for u in bar:
        try:
            docs.append(fetch_url(u, source=source, http=http,
                                  bronze_root=bronze_root))
        except RuntimeError as e:
            log.warning("skip %s: %s", u, e)
            continue
        time.sleep(delay)
    log.info("crawl done: %d/%d pages fetched", len(docs), len(targets))
    return docs
