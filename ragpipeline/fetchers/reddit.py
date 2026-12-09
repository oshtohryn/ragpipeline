"""Reddit fetcher via the public JSON API."""
from datetime import datetime, timezone
from urllib.parse import urlparse

from ragpipeline.fetchers._common import _http_client, _now
from ragpipeline.models import Document
from ragpipeline.utils import slugify


def _iso_date(value) -> str:
    """Reddit epoch (seconds, sometimes str/None) -> YYYY-MM-DD, '' on junk."""
    try:
        return (datetime.fromtimestamp(float(value), tz=timezone.utc)
                .date().isoformat())
    except (TypeError, ValueError, OSError):
        return ""


def _post_flair_tags(post: dict) -> list[str]:
    flair = post.get("link_flair_text") or ""
    return [flair] if flair else []


# www.reddit.com 403s unauthenticated JSON requests; old.reddit.com usually
# works, but some networks get blocked too — PullPush archive is the fallback.
_REDDIT_BASE = "https://old.reddit.com"
PULLPUSH_BASE = "https://api.pullpush.io"
_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")


def fetch_reddit(subreddit: str, limit: int = 25, sort: str = "top",
                 http=None, delay: float = 1.0, bronze_root=None) -> list[Document]:
    """Pull subreddit threads: official JSON API first, PullPush fallback."""
    import logging
    import time

    log = logging.getLogger("ragpipeline.fetch")
    client = _http_client(http)
    source = f"reddit-r-{slugify(subreddit)}"
    try:
        log.info("reddit: trying official API for r/%s", subreddit)
        docs = _fetch_reddit_official(client, subreddit, limit, sort,
                                      source, delay, bronze_root)
        if docs:
            log.info("reddit: official API gave %d docs", len(docs))
            return docs
        log.warning("reddit: official API returned nothing, "
                    "falling back to PullPush")
    except RuntimeError as e:
        log.warning("reddit: official API failed (%s), "
                    "falling back to PullPush", e)
    docs = _fetch_reddit_pullpush(client, subreddit, limit, sort, source,
                                  delay, bronze_root)
    log.info("reddit: PullPush gave %d docs", len(docs))
    return docs


def _fetch_reddit_official(client, subreddit, limit, sort, source, delay,
                           bronze_root=None):
    import logging
    import time

    log = logging.getLogger("ragpipeline.fetch")
    base = f"{_REDDIT_BASE}/r/{subreddit}/{sort}.json"
    resp = _get_json(client, base, {"limit": min(limit, 100)})
    if bronze_root is not None:
        from ragpipeline.medallion import bronze_path
        import json as _json
        bronze_path(bronze_root, "reddit-listing",
                    f"r-{subreddit}-{sort}", _json.dumps(resp))
    children = resp.get("data", {}).get("children", [])
    docs = []
    try:
        from tqdm import tqdm
        bar = tqdm(children[:limit], desc=f"reddit r/{subreddit}",
                   unit="thread")
    except ImportError:
        bar = children[:limit]
    for child in bar:
        post = child.get("data", {})
        pid = post.get("id", "")
        title = post.get("title", "")
        selftext = post.get("selftext", "") or ""
        permalink = _REDDIT_BASE + post.get("permalink", "")
        comments_text = ""
        if selftext.strip():
            try:
                cresp = _get_json(client, permalink + ".json", {})
                comments_text = _flatten_comments(cresp)
            except RuntimeError:
                comments_text = ""
        body = "\n".join(x for x in [title, selftext, comments_text]
                         if x.strip())
        if len(body.strip()) < 40:
            continue
        docs.append(Document(
            doc_id=f"reddit-{pid}",
            source=source,
            title=title,
            text=body,
            url=permalink,
            collected_at=_now(),
            author=post.get("author", ""),
            posted_at=_iso_date(post.get("created_utc")),
            tags=_post_flair_tags(post),
            thread_id=pid, parent_id="",
        ))
        time.sleep(delay)
    log.info("official API: %d usable threads", len(docs))
    return docs


def _fetch_reddit_pullpush(client, subreddit, limit, sort, source, delay,
                           bronze_root=None):
    """PullPush archive: posts only (no comment trees).

    PullPush replicas return wildly varying page sizes per request
    (10 vs 50 vs 100 for the same query, verified live 2026-12-09),
    so batches are merged by post id across attempts until `limit`
    posts are collected or attempts run out.
    """
    import time
    sort_type = "score" if sort == "top" else sort
    url = (f"{PULLPUSH_BASE}/reddit/search/submission/"
           f"?subreddit={subreddit}&size={min(limit, 100)}"
           f"&sort=desc&sort_type={sort_type}")
    import httpx
    merged: dict = {}
    for attempt in range(5):
        # PullPush is slow (180s beats the 60s default) AND pins partial
        # results to keep-alive connections, so real clients are
        # recreated per attempt; injected fakes are used as-is
        use = client
        closer = None
        if isinstance(client, httpx.Client):
            closer = httpx.Client(follow_redirects=True, verify=False,
                                  headers={"User-Agent": _UA})
            use = closer
        try:
            resp = _get_json(use, url, {}, timeout=180.0)
        finally:
            if closer is not None:
                closer.close()
        batch = resp.get("data", []) or []
        for p in batch:
            pid = p.get("id")
            if pid and pid not in merged:
                merged[pid] = p
        if len(merged) >= limit or not batch:
            break
        time.sleep(2)
    resp = {"data": list(merged.values())[:limit]}
    if bronze_root is not None:
        from ragpipeline.medallion import bronze_path
        import json as _json
        bronze_path(bronze_root, "pullpush-listing",
                    f"r-{subreddit}-{sort}", _json.dumps(resp))
    docs = []
    posts = resp.get("data", [])
    try:
        from tqdm import tqdm
        bar = tqdm(posts, desc=f"reddit r/{subreddit} (pullpush)",
                   unit="post")
    except ImportError:
        bar = posts
    for post in bar:
        pid = post.get("id", "")
        title = post.get("title", "")
        selftext = post.get("selftext", "") or ""
        if title.strip().lower().startswith("[ removed"):
            continue
        body = "\n".join(x for x in [title, selftext] if x.strip())
        if len(body.strip()) < 40:  # skip link-only / trivial posts
            continue
        docs.append(Document(
            doc_id=f"reddit-{pid}",
            source=source,
            title=title,
            text=body,
            url=f"https://www.reddit.com{post.get('permalink', '')}",
            collected_at=_now(),
            author=post.get("author", ""),
            posted_at=_iso_date(post.get("created_utc")),
            tags=_post_flair_tags(post),
            thread_id=pid, parent_id="",
        ))
        time.sleep(delay)
    return docs


def _get_json(client, url, params, timeout: float | None = None):
    import json as _json
    import time
    import httpx
    kw = {"User-Agent": _UA}
    extra = {} if timeout is None else {"timeout": timeout}
    # NOTE: httpx client.get(params={}) changes what PullPush serves
    # (10 vs 50 posts, verified live) — omit empty params entirely
    if params:
        extra["params"] = params
    last = None
    for attempt in range(3):
        try:
            resp = client.get(url, headers=kw, **extra)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            last = f"{type(e).__name__}"
            time.sleep(2 ** (attempt + 1))
            continue
        if resp.status_code == 200:
            try:
                return resp.json()
            except (ValueError, _json.JSONDecodeError):
                # 200 but not JSON (blocked/HTML interstitial): retry
                last = "non-JSON body"
                time.sleep(2 ** (attempt + 1))
                continue
        elif resp.status_code == 429 or resp.status_code >= 500:
            # 429 rate limit; 5xx flakiness (PullPush 500s under load)
            last = f"HTTP {resp.status_code}"
            time.sleep(2 ** (attempt + 1))
            continue
        else:
            raise RuntimeError(
                f"reddit fetch failed {resp.status_code}: {url}")
    raise RuntimeError(f"reddit fetch exhausted retries ({last}): {url}")


def _flatten_comments(comment_node, depth: int = 0, max_depth: int = 3) -> str:
    """Flatten a reddit comment tree into readable text (top-level first).

    Accepts either the raw link listing (a list of t1/t3 nodes) or a
    comment node dict with a 'data.children' tree.
    """
    out = []
    if isinstance(comment_node, list):
        children = comment_node
    elif isinstance(comment_node, dict):
        children = comment_node.get("data", {}).get("children", [])
    else:
        children = []
    for child in children:
        data = child.get("data", {})
        kind = child.get("kind")
        if kind == "t3":
            # link listing: recurse into the post's comment tree
            out.append(_flatten_comments(
                {"data": data}, depth, max_depth))
            continue
        if kind != "t1":
            continue
        body = (data.get("body") or "").strip()
        if body and body not in ("[deleted]", "[removed]"):
            author = data.get("author", "?")
            score = data.get("score", 0)
            out.append(f"[{author} (+{score})] {body}")
        if depth < max_depth:
            replies = data.get("replies")
            if isinstance(replies, dict):
                out.append(_flatten_comments(replies, depth + 1, max_depth))
    return "\n".join(out)
