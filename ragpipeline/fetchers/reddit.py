"""Reddit fetcher via the public JSON API."""
from urllib.parse import urlparse

from ragpipeline.fetchers._common import _http_client, _now
from ragpipeline.models import Document
from ragpipeline.utils import slugify


def fetch_reddit(subreddit: str, limit: int = 25, sort: str = "top",
                 http=None, delay: float = 1.0) -> list[Document]:
    """Pull subreddit threads via the public JSON API (no key needed)."""
    import time

    client = _http_client(http)
    base = f"https://www.reddit.com/r/{subreddit}/{sort}.json"
    resp = _get_json(client, base, {"limit": min(limit, 100)})
    children = resp.get("data", {}).get("children", [])
    docs = []
    source = f"reddit-r-{slugify(subreddit)}"
    for child in children[:limit]:
        post = child.get("data", {})
        pid = post.get("id", "")
        title = post.get("title", "")
        selftext = post.get("selftext", "") or ""
        permalink = "https://www.reddit.com" + post.get("permalink", "")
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


def _get_json(client, url, params):
    import time
    for attempt in range(3):
        resp = client.get(url, params=params,
                          headers={"User-Agent": "ragpipeline/0.2"})
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429:
            time.sleep(2 ** (attempt + 1))
            continue
        raise RuntimeError(f"reddit fetch failed {resp.status_code}: {url}")
    raise RuntimeError(f"reddit fetch exhausted retries: {url}")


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
