"""Fake HTTP layer for fetcher tests: no real network."""
import json
from contextlib import contextmanager


class FakeResponse:
    def __init__(self, status_code=200, text="", json_data=None, url=""):
        self.status_code = status_code
        # json-only responses also carry their bytes: _get_capped streams
        # the body and re-parses it, so iter_bytes must not be empty
        if json_data is not None and not text:
            text = json.dumps(json_data)
        self.text = text
        self._json = json_data
        self.url = url
        self.headers = {"Content-Type": "text/html"}

    def json(self):
        if self._json is None:
            raise ValueError("no json")
        return self._json

    def iter_bytes(self, chunk_size=65536):
        """Chunked body — the shape _get_capped consumes via client.stream."""
        data = self.text.encode("utf-8")
        for i in range(0, len(data), chunk_size):
            yield data[i:i + chunk_size]


class FakeHTTP:
    """Records requests, returns queued responses (or a default)."""

    def __init__(self, routes=None, default=None):
        self.routes = routes or {}   # url-prefix -> FakeResponse or callable
        self.default = default
        self.requests = []           # list of (method, url)

    def get(self, url, **kw):
        self.requests.append(("GET", url))
        for prefix, resp in self.routes.items():
            if url.startswith(prefix):
                return resp(url) if callable(resp) else resp
        if self.default is not None:
            return self.default
        return FakeResponse(404, "not found")

    @contextmanager
    def stream(self, method, url, **kw):
        yield self.get(url, **kw)


ARTICLE_HTML = """<html><head><title>Skin Depth Explained</title></head>
<body><nav>menu junk home about</nav>
<article>
<h1>Skin depth in conductors</h1>
<p>Skin depth is the distance into a conductor where the current density
falls to about 37 percent of its surface value. At radio frequencies this
effect forces current to flow near the surface, increasing effective
resistance and losses in traces and wires alike.</p>
<p>Designers combat skin effect by using silver plating, litz wire, or by
choosing conductor geometries that maximize surface area for a given
cross section. The effect grows with the square root of frequency.</p>
</article>
<footer>copyright junk links</footer>
</body></html>"""
