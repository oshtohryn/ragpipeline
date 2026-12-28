"""Topic manifests + collect runner."""
import argparse
import types

import pytest

from ragpipeline.guardrails import GuardrailError
from ragpipeline.topics import SourceSpec, Topic, build_args, load_topic

MANIFEST = """
topic: rf-engineer
sources:
  - type: url
    url: https://example.com/a
  - type: crawl
    url: https://example.com/b
    max_pages: 10
  - type: file
    path: notes.md
  - type: stackexchange
    site: electronics.stackexchange.com
    tagged: rf
  - type: youtube
    channel: "@w2ae"
  - type: book
    pdf: rf.pdf
"""


def _write(tmp_path, text, name="topic.yaml"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_load_topic_all_types(tmp_path):
    topic = load_topic(_write(tmp_path, MANIFEST))
    assert topic.name == "rf-engineer"
    assert [s.type for s in topic.sources] == [
        "url", "crawl", "file", "stackexchange", "youtube",
        "book"]
    assert isinstance(topic.sources[0], SourceSpec)
    assert topic.sources[0].params["url"] == "https://example.com/a"


def test_load_topic_bad_type(tmp_path):
    p = _write(tmp_path, "topic: x\nsources:\n  - type: tweets\n    x: 1\n")
    with pytest.raises(GuardrailError) as ei:
        load_topic(p)
    assert "tweets" in str(ei.value)


def test_load_topic_empty_sources(tmp_path):
    p = _write(tmp_path, "topic: x\nsources: []\n")
    with pytest.raises(GuardrailError):
        load_topic(p)


def test_load_topic_duplicate_source(tmp_path):
    p = _write(tmp_path, "topic: x\nsources:\n  - type: url\n    url: https://a\n"
                "  - type: url\n    url: https://a\n")
    with pytest.raises(GuardrailError):
        load_topic(p)


def test_build_args_stackexchange_defaults():
    spec = SourceSpec(type="stackexchange",
                      params={"site": "electronics.stackexchange.com",
                              "tagged": "rf"})
    ns = build_args(spec, "cfg.yaml")
    assert isinstance(ns, argparse.Namespace)
    assert ns.site == "electronics.stackexchange.com"
    assert ns.tagged == "rf"
    assert ns.max == 50
    assert ns.min_score == 0
    assert ns.min_answer_score == 0
    assert ns.config == "cfg.yaml"


def test_build_args_overrides_and_youtube():
    spec = SourceSpec(type="stackexchange",
                      params={"site": "s.stackexchange.com",
                              "tagged": "antenna", "max": 7,
                              "min_answer_score": 2})
    ns = build_args(spec, "c.yaml")
    assert ns.max == 7
    assert ns.min_answer_score == 2
    yt = build_args(SourceSpec(type="youtube", params={"channel": "@x"}),
                    "c.yaml")
    assert yt.channel == "@x"
    assert yt.urls == []
    assert yt.max_videos == 10


def test_cmd_collect_isolates_failures(tmp_path, monkeypatch, capsys):
    from ragpipeline import __main__ as cli

    ran = []

    def make(name):
        def f(args):
            ran.append(args.url)
            if args.url.endswith("bad"):
                raise RuntimeError("boom")
        return f

    monkeypatch.setattr(cli, "cmd_ingest_url", make("u"))
    monkeypatch.setattr(cli, "build_embedder",
                        lambda *a, **k: types.SimpleNamespace(warm=lambda: None))

    cfg_path = _write(tmp_path, "llm_url: http://fake/v1\n"
                                "llm_model: m\nembed_model: fake\n"
                                f"data_dir: {tmp_path / 'data'}\n",
                      name="config.yaml")
    p = _write(tmp_path, "topic: t\nsources:\n"
                 "  - type: url\n    url: https://a\n"
                 "  - type: url\n    url: https://bad\n"
                 "  - type: url\n    url: https://c\n")
    # one failed source must not sink the rest, but the run exits 1
    with pytest.raises(SystemExit) as ei:
        cli.main(["collect", str(p), "--config", str(cfg_path)])
    assert ei.value.code == 1
    out = capsys.readouterr().out
    assert ran == ["https://a", "https://bad", "https://c"]
    assert "failed" in out and "ok" in out


def test_collect_only_filter(tmp_path, monkeypatch):
    from ragpipeline import __main__ as cli

    ran = []
    monkeypatch.setattr(cli, "cmd_ingest_url",
                        lambda args: ran.append(args.url))
    monkeypatch.setattr(cli, "cmd_ingest_stackexchange",
                        lambda args: ran.append("se"))
    monkeypatch.setattr(cli, "build_embedder",
                        lambda *a, **k: types.SimpleNamespace(warm=lambda: None))

    cfg_path = _write(tmp_path, "llm_url: http://fake/v1\n"
                                "llm_model: m\nembed_model: fake\n"
                                f"data_dir: {tmp_path / 'data'}\n",
                      name="config.yaml")
    p = _write(tmp_path, "topic: t\nsources:\n"
                "  - type: url\n    url: https://a\n"
                "  - type: stackexchange\n    site: x.stackexchange.com\n"
                "    tagged: y\n")
    cli.main(["collect", str(p), "--only", "stackexchange",
              "--config", str(cfg_path)])
    assert ran == ["se"]

def test_cmd_collect_exits_nonzero_on_failures(tmp_path, monkeypatch):
    from ragpipeline import __main__ as cli
    import pytest as _pytest

    def make(args):
        if args.url.endswith("bad"):
            raise RuntimeError("boom")

    monkeypatch.setattr(cli, "cmd_ingest_url", make)
    monkeypatch.setattr(cli, "build_embedder",
                        lambda *a, **k: types.SimpleNamespace(warm=lambda: None))
    cfg_path = _write(tmp_path, "llm_url: http://fake/v1\n"
                                "llm_model: m\nembed_model: fake\n"
                                f"data_dir: {tmp_path / 'data'}\n",
                      name="config.yaml")
    p = _write(tmp_path, "topic: t\nsources:\n"
                 "  - type: url\n    url: https://bad\n")
    with _pytest.raises(SystemExit) as ei:
        cli.main(["collect", str(p), "--config", str(cfg_path)])
    assert ei.value.code == 1


def test_cmd_collect_only_bogus_type_exits_nonzero(tmp_path, monkeypatch):
    from ragpipeline import __main__ as cli
    import pytest as _pytest

    monkeypatch.setattr(cli, "cmd_ingest_url", lambda args: None)
    monkeypatch.setattr(cli, "build_embedder",
                        lambda *a, **k: types.SimpleNamespace(warm=lambda: None))
    cfg_path = _write(tmp_path, "llm_url: http://fake/v1\n"
                                "llm_model: m\nembed_model: fake\n"
                                f"data_dir: {tmp_path / 'data'}\n",
                      name="config.yaml")
    p = _write(tmp_path, "topic: t\nsources:\n"
                 "  - type: url\n    url: https://a\n")
    with _pytest.raises(SystemExit) as ei:
        cli.main(["collect", str(p), "--only", "podcast",
                  "--config", str(cfg_path)])
    assert ei.value.code == 1


def test_build_args_delay_defaults_and_override():
    from ragpipeline.topics import SourceSpec, build_args
    ns = build_args(SourceSpec(type="stackexchange",
                               params={"site": "x", "tagged": "y"}),
                    "c.yaml")
    assert ns.delay == 1.0
    ns = build_args(SourceSpec(type="stackexchange",
                               params={"site": "x", "tagged": "y",
                                       "delay": 4.0}), "c.yaml")
    assert ns.delay == 4.0
    ns = build_args(SourceSpec(type="stackexchange",
                               params={"site": "x", "tagged": "y"}), "c.yaml")
    assert ns.delay == 1.0


def test_cmd_collect_zero_docs_counts_as_failure(tmp_path, monkeypatch,
                                                 capsys):
    # a command that fetched zero documents returns False: collect must
    # count it as a failure, not print "ok"
    from ragpipeline import __main__ as cli

    monkeypatch.setattr(cli, "cmd_ingest_url", lambda args: False)
    monkeypatch.setattr(cli, "build_embedder",
                        lambda *a, **k: types.SimpleNamespace(warm=lambda: None))
    cfg_path = _write(tmp_path, "llm_url: http://fake/v1\n"
                                "llm_model: m\nembed_model: fake\n"
                                f"data_dir: {tmp_path / 'data'}\n",
                      name="config.yaml")
    p = _write(tmp_path, "topic: t\nsources:\n"
                 "  - type: url\n    url: https://a\n")
    with pytest.raises(SystemExit) as ei:
        cli.main(["collect", str(p), "--config", str(cfg_path)])
    assert ei.value.code == 1
    out = capsys.readouterr().out
    assert "failed: no documents fetched" in out
    assert "0 ok, 1 failed" in out


def test_topics_video_type(tmp_path):
    m = tmp_path / "t.yaml"
    m.write_text("name: t\nsources:\n  - type: video\n    path: ./videos\n",
                 encoding="utf-8")
    topic = load_topic(m)
    src = topic.sources[0]
    assert src.type == "video"
    assert src.params["path"] == "./videos"
