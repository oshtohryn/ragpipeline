import json

import httpx
import pytest
from ragstore.errors import EmbedError

from ragstore import HttpEmbedder


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def _ok_handler(request):
    body = json.loads(request.content)
    assert body["model"] == "bge-m3"
    assert body["input"] == ["a", "b"]
    return httpx.Response(200, json={"data": [
        {"index": 1, "embedding": [0.2, 0.2]},
        {"index": 0, "embedding": [0.1, 0.1]},
    ]})


def test_embed_success_sorts_by_index():
    emb = HttpEmbedder("http://x/v1", "bge-m3",
                       client=_client(_ok_handler))
    assert emb.embed(["a", "b"]) == [[0.1, 0.1], [0.2, 0.2]]


def test_embed_http_error_no_retry():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(500, json={"error": "boom"})

    emb = HttpEmbedder("http://x/v1", "bge-m3", client=_client(handler))
    with pytest.raises(EmbedError):
        emb.embed(["a"])
    assert len(calls) == 1


def test_embed_connection_error_retries_once():
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ConnectError("refused")

    emb = HttpEmbedder("http://x/v1", "bge-m3", client=_client(handler))
    with pytest.raises(EmbedError):
        emb.embed(["a"])
    assert len(calls) == 2


def test_embed_bad_payload_raises():
    def handler(request):
        return httpx.Response(200, json={"result": "not-an-embedding-api"})

    emb = HttpEmbedder("http://x/v1", "bge-m3", client=_client(handler))
    with pytest.raises(EmbedError):
        emb.embed(["a"])


def test_embed_empty_texts():
    emb = HttpEmbedder("http://x/v1", "bge-m3",
                       client=_client(_ok_handler))
    assert emb.embed([]) == []

def test_http_embedder_splits_large_payloads():
    """One embed() call with more texts than the batch size sends several
    smaller requests — a single giant payload used to OOM the server."""
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(len(body["input"]))
        return httpx.Response(200, json={"data": [
            {"index": i, "embedding": [0.1, 0.2, 0.3, 0.4]}
            for i in range(len(body["input"]))]})

    e = HttpEmbedder("http://x/v1", "m", batch_size=4,
                     client=httpx.Client(transport=httpx.MockTransport(handler)))
    out = e.embed([f"t{i}" for i in range(10)])
    assert seen == [4, 4, 2]
    assert len(out) == 10


def test_http_embedder_single_request_under_limit():
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(len(body["input"]))
        return httpx.Response(200, json={"data": [
            {"index": i, "embedding": [0.1, 0.2, 0.3, 0.4]}
            for i in range(len(body["input"]))]})

    e = HttpEmbedder("http://x/v1", "m", batch_size=32,
                     client=httpx.Client(transport=httpx.MockTransport(handler)))
    e.embed([f"t{i}" for i in range(10)])
    assert seen == [10]
