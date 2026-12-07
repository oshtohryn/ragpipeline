"""Shared fetcher helpers."""
import re
from datetime import datetime, timezone
from urllib.parse import urlparse

from ragpipeline.models import Document
from ragpipeline.utils import slugify


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _http_client(http=None, timeout: float = 60.0):
    if http is not None:
        return http
    import httpx
    return httpx.Client(follow_redirects=True, verify=False, timeout=timeout,
                        headers={"User-Agent": "ragpipeline/0.2 (local research)"})
