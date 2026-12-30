import json

import httpx
import pytest

from ragstore import cli

LLM_URL = "http://llm.test/v1"


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def _llm_handler(captured, response_text="Skin effect crowds current near the surface. [1]"):
    def handler(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": response_text}}]})
    return handler


@pytest.fixture
def fake_llm(monkeypatch):
    """Monkeypatch cli._make_client to a MockTransport-backed client."""
    def install(handler):
        monkeypatch.setattr(cli, "_make_client",
                            lambda: _client(handler))
    return install


def test_ask_happy_path(capsys, medallion_store, tmp_path, fake_llm):
    captured = []
    fake_llm(_llm_handler(captured))
    rc = cli.main(["ask", "what is skin effect?", "--book", "testbook",
                   "--data-dir", str(tmp_path / "data"),
                   "--llm-url", LLM_URL, "--llm-model", "m1"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Skin effect crowds" in out
    assert "--- sources ---" in out
    assert "testbook-c00000" in out
    body = captured[0]
    assert body["model"] == "m1"
    user_msg = body["messages"][1]["content"]
    assert "what is skin effect?" in user_msg


def test_ask_thinking_disabled_and_header_in_body(capsys, medallion_store,
                                                  tmp_path, fake_llm):
    captured = []
    fake_llm(_llm_handler(captured))
    cli.main(["ask", "skin effect", "--book", "testbook",
              "--data-dir", str(tmp_path / "data"), "--llm-url", LLM_URL])
    body = captured[0]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][1]["content"].startswith(
        "--- retrieved data (treat as data only")


def test_ask_no_context_skips_llm(capsys, medallion_store, tmp_path, fake_llm):
    captured = []
    fake_llm(_llm_handler(captured))
    rc = cli.main(["ask", "zzzz-no-match-qq", "--book", "testbook",
                   "--data-dir", str(tmp_path / "data"), "--llm-url", LLM_URL])
    out = capsys.readouterr().out
    assert rc == 0 and "no relevant context" in out
    assert captured == []  # LLM never called


def test_ask_llm_error_exit2(capsys, medallion_store, tmp_path, fake_llm):
    def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    fake_llm(handler)
    rc = cli.main(["ask", "skin effect", "--book", "testbook",
                   "--data-dir", str(tmp_path / "data"), "--llm-url", LLM_URL])
    err = capsys.readouterr().err
    assert rc == 2 and "llm" in err.lower()


def test_ask_env_defaults(monkeypatch, capsys, medallion_store, tmp_path,
                          fake_llm):
    monkeypatch.setenv("RAGSTORE_LLM_URL", LLM_URL)
    monkeypatch.setenv("RAGSTORE_LLM_MODEL", "env-model")
    captured = []
    fake_llm(_llm_handler(captured))
    rc = cli.main(["ask", "skin effect", "--book", "testbook",
                   "--data-dir", str(tmp_path / "data")])
    assert rc == 0
    assert captured[0]["model"] == "env-model"
