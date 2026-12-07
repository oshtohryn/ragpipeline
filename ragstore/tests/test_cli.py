import json

import pytest

from helpers import Fake8
from ragstore import cli


def _args_book(store_name="testbook"):
    return ["--book", store_name]


def test_cli_search_lexical(capsys, medallion_store, tmp_path):
    rc = cli.main(["search", "skin effect", *_args_book(),
                   "--data-dir", str(tmp_path / "data"), "--k", "2"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[1] " in out and "testbook-c00000" in out


def test_cli_search_json(capsys, medallion_store, tmp_path):
    rc = cli.main(["search", "skin effect", *_args_book(),
                   "--data-dir", str(tmp_path / "data"), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    recs = json.loads(out)
    assert recs and "chunk_id" in recs[0] and "text" in recs[0]


def test_cli_search_kind_filter(capsys, medallion_store, tmp_path):
    cli.main(["search", "skin effect", *_args_book(),
              "--data-dir", str(tmp_path / "data"),
              "--kind", "quote", "--json"])
    recs = json.loads(capsys.readouterr().out)
    assert all(r["kind"] == "quote" for r in recs)


def test_cli_search_embed_url_builds_http_embedder(monkeypatch, capsys,
                                                   medallion_store, tmp_path):
    monkeypatch.setenv("RAGSTORE_EMBED_URL", "http://x/v1")
    seen = {}

    class SpyEmbedder:
        def __init__(self, url, model):
            seen["url"], seen["model"] = url, model

        def embed(self, texts):
            return Fake8().embed(texts)

    monkeypatch.setattr(cli, "HttpEmbedder", SpyEmbedder)
    rc = cli.main(["search", "skin effect", *_args_book(),
                   "--data-dir", str(tmp_path / "data"), "--json"])
    assert rc == 0
    assert seen == {"url": "http://x/v1", "model": "bge-m3"}
    assert json.loads(capsys.readouterr().out)


def test_cli_missing_book_exit2(capsys, medallion_store, tmp_path):
    rc = cli.main(["search", "q", "--book", "typo",
                   "--data-dir", str(tmp_path / "data")])
    err = capsys.readouterr().err
    assert rc == 2 and "available" in err


def test_cli_figures(capsys, medallion_store, tmp_path):
    figdir = medallion_store.parent / "figures"
    figdir.mkdir()
    (figdir / "testbook-fig0003-beef1234.png").write_bytes(b"x")
    rc = cli.main(["figures", *_args_book(),
                   "--data-dir", str(tmp_path / "data")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "testbook-fig0003-beef1234" in out and "p3" in out


def test_cli_figures_empty(capsys, legacy_store, tmp_path):
    rc = cli.main(["figures", "--book", "legacybook",
                   "--data-dir", str(tmp_path / "data")])
    assert rc == 0
    assert "no figures" in capsys.readouterr().out