
import pytest

from ragpipeline.config import Config
from ragpipeline.llm import LLMClient, parse_classification
from ragpipeline.models import Classification


def _config():
    return Config(llm_url="http://fake/v1", llm_model="m", embed_model="e",
                  data_dir=None)


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class _Chat:
    def __init__(self, completions):
        self.completions = completions


class FakeTransport:
    def __init__(self, responses):
        self._completions = FakeCompletions(responses)
        self.chat = _Chat(self._completions)


def _resp(content):
    class Msg:
        pass

    m = Msg()
    m.content = content
    class Choice:
        pass
    c = Choice()
    c.message = m
    class R:
        pass
    r = R()
    r.choices = [c]
    return r


def _client(responses):
    t = FakeTransport(responses)
    return LLMClient(_config(), transport=t)


# transport attribute used by tests below is the FakeTransport itself


def test_chat_json_sends_enable_thinking_false():
    t = FakeTransport([_resp('{"kind": "concept", "score": 0.9, "summary": "s"}')])
    client = LLMClient(_config(), transport=t)
    out = client.chat_json("sys", "usr")
    assert out == {"kind": "concept", "score": 0.9, "summary": "s"}
    kw = t.chat.completions.calls[0]
    assert kw["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert kw["model"] == "m"


def test_retries_on_transient_error():
    t = FakeTransport([RuntimeError("boom"), RuntimeError("boom"),
                       _resp('{"kind": "quote", "score": 0.5, "summary": "q"}')])
    client = LLMClient(_config(), transport=t)
    out = client.chat_json("sys", "usr")
    assert out["kind"] == "quote"
    assert len(t.chat.completions.calls) == 3


def test_gives_up_after_three_failures():
    client = _client([RuntimeError("a"), RuntimeError("b"), RuntimeError("c")])
    with pytest.raises(RuntimeError):
        client.chat_json("sys", "usr")


def test_parse_classification_valid():
    c = parse_classification({"kind": "argument", "score": 0.8, "summary": "x"},
                             chunk_id="c1")
    assert c == Classification(chunk_id="c1", kind="argument", score=0.8,
                               summary="x")


def test_parse_classification_garbage_falls_back():
    c = parse_classification(None, chunk_id="c1")
    assert c.chunk_id == "c1"
    assert c.kind == "concept"
    assert c.score == 0.5
    c2 = parse_classification({"kind": "nonsense", "score": "abc"}, chunk_id="c2")
    assert c2.kind == "concept"
    assert c2.score == 0.5


def test_parse_classification_clamps_score():
    c = parse_classification({"kind": "quote", "score": 5, "summary": "x"},
                             chunk_id="c3")
    assert c.score == 1.0


def test_extract_json_ignores_trailing_prose():
    from ragpipeline.llm import _extract_json
    out = _extract_json('{"kind": "quote", "score": 0.9}\n\nHope that helps!')
    assert out == {"kind": "quote", "score": 0.9}


def test_extract_json_takes_first_of_two_documents():
    from ragpipeline.llm import _extract_json
    out = _extract_json('[{"a": 1}]\n[{"b": 2}]')
    assert out == [{"a": 1}]


def test_stats_track_calls_tokens_and_seconds():
    resp = _resp('{"kind": "concept", "score": 0.9, "summary": "s"}')

    class Usage:
        prompt_tokens = 120
        completion_tokens = 30

    resp.usage = Usage()
    client = LLMClient(_config(), transport=FakeTransport([resp]))
    assert client.stats_summary() == {}          # nothing spent yet
    client.chat_json("sys", "usr")
    s = client.stats_summary()
    assert s["calls"] == 1 and s["llm_s"] >= 0 and s["tokps"] >= 0
    assert client.stats["prompt_tokens"] == 120
    assert client.stats["completion_tokens"] == 30


def test_stats_stay_empty_when_every_attempt_fails():
    client = _client([RuntimeError("x"), RuntimeError("y"), RuntimeError("z")])
    with pytest.raises(RuntimeError):
        client.chat_json("sys", "usr")
    assert client.stats_summary() == {}   # no completed call: nothing to report


def test_is_local_url():
    from ragpipeline.utils import is_local_url
    assert is_local_url("http://127.0.0.1:9931/v1")
    assert is_local_url("http://localhost:8080")
    assert is_local_url("https://[::1]:8080/v1")
    assert is_local_url("http://192.168.1.5:9931")
    assert is_local_url("http://10.0.0.2/v1")
    assert not is_local_url("https://api.openai.com/v1")
    assert not is_local_url("https://llm.example.com/v1")
    assert not is_local_url("not a url")


def test_safe_http_client_verify_scope(monkeypatch):
    """Local hosts skip TLS verification (plain-http llama-server);
    public endpoints keep httpx's default verification."""
    import httpx

    from ragpipeline import llm as llm_mod

    seen = {}

    class FakeClient:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(httpx, "Client", FakeClient)
    llm_mod._safe_http_client("http://127.0.0.1:9931/v1")
    assert seen == {"verify": False}
    seen.clear()
    llm_mod._safe_http_client("https://api.openai.com/v1")
    assert seen == {}   # default verification kept
