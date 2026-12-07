"""Reddit fetcher via the public JSON API."""
from urllib.parse import urlparse

from ragpipeline.fetchers._common import _http_client, _now
from ragpipeline.models import Document
from ragpipeline.utils import slugify


# www.reddit.com 403s unauthenticated JSON requests; old.reddit.com usually
# works, but some networks get blocked too — PullPush archive is the fallback.
_REDDIT_BASE = "https://old.reddit.com"
PULLPUSH_BASE = "https://api.pullpush.io"
_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")


def fetch_reddit(subreddit: str, limit: int = 25, sort: str = "top",
                 http=None, delay: float = 1.0) -> list[Document]:
    """Pull subreddit threads: official JSON API first, PullPush fallback."""
    import time

    client = _http_client(http)
    source = f"reddit-r-{slugify(subreddit)}"
    try:
        docs = _fetch_reddit_official(client, subreddit, limit, sort,
                                      source, delay)
        if docs:
            return docs
    except RuntimeError:
        pass
    return _fetch_reddit_pullpush(client, subreddit, limit, sort, source,
                                  delay)


def _fetch_reddit_official(client, subreddit, limit, sort, source, delay):
    import time
    base = f"{_REDDIT_BASE}/r/{subreddit}/{sort}.json"
    resp = _get_json(client, base, {"limit": min(limit, 100)})
    children = resp.get("data", {}).get("children", [])
    docs = []
    for child in children[:limit]:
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
        if not body.strip():
            continue
        docs.append(Document(
            doc_id=f"reddit-{pid}",
            source=source,
            title=title,
            text=body,
            url=permalink,
            collected_at=_now(),
        ))
        time.sleep(delay)
    return docs


def _fetch_reddit_pullpush(client, subreddit, limit, sort, source, delay):
    """PullPush archive: posts only (no comment trees)."""
    import time
    sort_type = "score" if sort == "top" else sort
    url = (f"{PULLPUSH_BASE}/reddit/search/submission/"
           f"?subreddit={subreddit}&size={min(limit, 100)}"
           f"&sort=desc&sort_type={sort_type}")
    resp = _get_json(client, url, {})
    docs = []
    for post in resp.get("data", [])[:limit]:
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
        ))
        time.sleep(delay)
    return docs


def _get_json(client, url, params):
    import json as _json
    import time
    import httpx
    last = None
    for attempt in range(3):
        try:
            resp = client.get(url, params=params, headers={"User-Agent": _UA})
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
        elif resp.status_code == 429:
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
