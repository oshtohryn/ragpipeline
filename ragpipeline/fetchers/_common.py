"""Shared fetcher helpers: UTC timestamps + one httpx client factory."""
from datetime import UTC, datetime

from ragpipeline.utils import is_local_url


def _now():
    return datetime.now(UTC).isoformat(timespec="seconds")


MAX_FETCH_BYTES = 50 * 1024 * 1024  # hard cap on one response body


class _CappedResponse:
    """Duck-typed httpx.Response for capped streaming fetches: the call
    sites only read status_code / text / json()."""

    def __init__(self, status_code: int, content: bytes, url: str,
                 headers: dict | None = None):
        self.status_code = status_code
        self.content = content
        self.url = url
        self.headers = headers or {}

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self):
        import json
        return json.loads(self.text)


def _get_capped(client, url: str, max_bytes: int = MAX_FETCH_BYTES):
    """GET with a hard body-size cap — a hostile host cannot stream an
    unbounded body into memory. Overflow raises ValueError; every call
    site already treats fetch errors as failures."""
    buf = bytearray()
    with client.stream("GET", url) as resp:
        status, headers = resp.status_code, dict(resp.headers)
        for chunk in resp.iter_bytes():
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError(
                    f"response from {url} exceeds {max_bytes} bytes")
    return _CappedResponse(status, bytes(buf), url, headers)


def _http_client(http=None, timeout: float = 60.0, url: str = ""):
    """One httpx client for fetchers. TLS verification is skipped only for
    loopback/private hosts (local-first dev servers); public https keeps
    httpx's default certificate checks."""
    if http is not None:
        return http
    import httpx
    verify = not (url and is_local_url(url))
    return httpx.Client(follow_redirects=True, verify=verify, timeout=timeout,
                        headers={"User-Agent": "ragpipeline/0.2 (local research)"})
