"""CLI command tests: monkeypatched fetchers + run_source, no network."""
from ragpipeline.models import Document


def _cfg(tmp_path, extra=""):
    p = tmp_path / "config.yaml"
    p.write_text(
        "llm_url: http://fake/v1\nllm_model: m\nembed_model: fake\n"
        f"data_dir: {tmp_path / 'data'}\n{extra}", encoding="utf-8")
    return p


def _doc():
    return Document(doc_id="se-q-42", source="se-electronics-rf",
                    title="t", text="body text here")


def test_cli_ingest_stackexchange(tmp_path, monkeypatch):
    from ragpipeline import __main__ as cli
    import ragpipeline.fetchers.stackexchange as se_mod
    import ragpipeline.flow as flow_mod

    calls = {}

    def fake_fetch(site, tagged, **kw):
        calls["fetch"] = (site, tagged, kw)
        return [_doc()]

    def fake_run_source(docs, cfg, data_dir, slug, **kw):
        calls["run"] = (slug, len(docs), data_dir)

    monkeypatch.setattr(se_mod, "fetch_stackexchange", fake_fetch)
    monkeypatch.setattr(flow_mod, "run_source", fake_run_source)
    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: None)

    cfg_path = _cfg(tmp_path, extra="se_api_key: abc123\n")
    cli.main(["ingest-stackexchange",
              "--site", "electronics.stackexchange.com",
              "--tagged", "rf", "--max", "5",
              "--min-score", "3", "--min-answer-score", "1",
              "--config", str(cfg_path)])

    site, tagged, kw = calls["fetch"]
    assert site == "electronics.stackexchange.com"
    assert tagged == "rf"
    assert kw["max_questions"] == 5
    assert kw["min_score"] == 3
    assert kw["min_answer_score"] == 1
    assert kw["api_key"] == "abc123"
    assert kw["bronze_root"].name == "se-electronics-rf"

    slug, n, data_dir = calls["run"]
    assert slug == "se-electronics-rf"
    assert n == 1
    assert data_dir == tmp_path / "data"


def test_cli_ingest_stackexchange_no_docs(tmp_path, monkeypatch, capsys):
    from ragpipeline import __main__ as cli
    import ragpipeline.fetchers.stackexchange as se_mod
    import ragpipeline.flow as flow_mod

    monkeypatch.setattr(se_mod, "fetch_stackexchange",
                        lambda *a, **kw: [])
    monkeypatch.setattr(flow_mod, "run_source",
                        lambda *a, **kw: (_ for _ in ()).throw(
                            AssertionError("run_source should not run")))
    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: None)

    cfg_path = _cfg(tmp_path)
    cli.main(["ingest-stackexchange",
              "--site", "ham.stackexchange.com", "--tagged", "antenna",
              "--config", str(cfg_path)])
    assert "no" in capsys.readouterr().out.lower()

def test_cli_ingest_youtube_channel(tmp_path, monkeypatch):
    from ragpipeline import __main__ as cli
    import ragpipeline.fetchers.youtube as yt_mod
    import ragpipeline.flow as flow_mod

    calls = {}
    monkeypatch.setattr(yt_mod, "fetch_youtube",
                        lambda **kw: calls.update(kw) or [_doc()])
    monkeypatch.setattr(flow_mod, "run_source",
                        lambda docs, cfg, data_dir, slug, **kw:
                        calls.update(run=(slug, len(docs))))
    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: None)

    cfg_path = _cfg(tmp_path)
    cli.main(["ingest-youtube", "--channel", "@w2ae",
              "--max-videos", "3", "--config", str(cfg_path)])
    assert calls["channel"] == "@w2ae"
    assert calls["max_videos"] == 3
    assert calls["bronze_root"].name == "yt-w2ae"
    assert calls["run"][0] == "yt-w2ae"


def test_cli_ingest_youtube_url_slug(tmp_path, monkeypatch):
    from ragpipeline import __main__ as cli
    import ragpipeline.fetchers.youtube as yt_mod
    import ragpipeline.flow as flow_mod

    calls = {}
    monkeypatch.setattr(yt_mod, "fetch_youtube",
                        lambda **kw: calls.update(kw) or [_doc()])
    monkeypatch.setattr(flow_mod, "run_source",
                        lambda docs, cfg, data_dir, slug, **kw:
                        calls.update(run=(slug, len(docs))))
    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: None)

    cfg_path = _cfg(tmp_path)
    cli.main(["ingest-youtube",
              "https://www.youtube.com/watch?v=abc123def45",
              "--config", str(cfg_path)])
    assert calls["run"][0] == "yt-abc123def45"


def test_cli_ingest_youtube_requires_target(tmp_path):
    from ragpipeline import __main__ as cli
    cfg_path = _cfg(tmp_path)
    import pytest
    with pytest.raises(SystemExit) as ei:
        cli.main(["ingest-youtube", "--config", str(cfg_path)])
    assert ei.value.code != 0


def test_build_embedder_cached_and_warm(monkeypatch):
    # collect warms the model once — with a per-model cache, every
    # source command reuses the same (already loaded) instance
    from ragpipeline import __main__ as cli
    from ragpipeline.store import Embedder

    loaded = []
    monkeypatch.setattr(Embedder, "_load",
                        lambda self: loaded.append(self.model_name)
                        or object())
    e1 = cli.build_embedder("m1")
    e2 = cli.build_embedder("m1")
    assert e1 is e2 and loaded == []
    e1.warm()
    assert loaded == ["m1"]


def test_build_embedder_remote_cached(monkeypatch):
    from ragpipeline.store import (HttpEmbedder, Embedder, _EMBEDDERS,
                                   build_embedder)
    _EMBEDDERS.clear()
    e1 = build_embedder("nomic-embed", "http://fake/v1", 768)
    e2 = build_embedder("nomic-embed", "http://fake/v1", 768)
    assert isinstance(e1, HttpEmbedder)
    assert e1.vector_dim == 768
    assert e1 is e2
    # different url -> different instance even for the same model name
    e3 = build_embedder("nomic-embed", "http://other/v1", 768)
    assert e3 is not e1
    # empty url -> local sentence-transformers embedder, also cached
    l1 = build_embedder("bge-m3", "", 1024)
    l2 = build_embedder("bge-m3", "", 1024)
    assert isinstance(l1, Embedder) and l1 is l2
    _EMBEDDERS.clear()


def test_cli_ingest_stackexchange_delay_passed_through(tmp_path, monkeypatch):
    from ragpipeline import __main__ as cli
    import ragpipeline.fetchers.stackexchange as se_mod
    import ragpipeline.flow as flow_mod

    calls = {}

    def fake_fetch(site, tagged, **kw):
        calls["fetch"] = kw
        return [_doc()]

    monkeypatch.setattr(se_mod, "fetch_stackexchange", fake_fetch)
    monkeypatch.setattr(flow_mod, "run_source",
                        lambda *a, **kw: None)
    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: None)

    cfg_path = _cfg(tmp_path)
    cli.main(["ingest-stackexchange", "--site", "ham.stackexchange.com",
              "--tagged", "antenna", "--delay", "2.5",
              "--config", str(cfg_path)])
    assert calls["fetch"]["delay"] == 2.5


def test_main_reconfigures_streams_for_unicode(tmp_path, monkeypatch):
    """Windows consoles default to cp1252 — main() must switch stdout and
    stderr to UTF-8 before anything prints (summaries contain Ω, –, …)."""
    import sys as _sys
    from ragpipeline import __main__ as cli

    calls = []

    class FakeStream:
        encoding = "cp1252"

        def reconfigure(self, **kw):
            calls.append(kw)

        def write(self, *a):
            pass

    monkeypatch.setattr(_sys, "stdout", FakeStream())
    monkeypatch.setattr(_sys, "stderr", FakeStream())
    try:
        cli.main([])  # no subcommand -> argparse error -> SystemExit(2)
    except SystemExit:
        pass
    assert {"encoding": "utf-8", "errors": "replace"} in calls


def test_source_slug_includes_path():
    # host-only slugs collide: five Wikipedia articles share one host
    # and would write to the same store, reusing each other's checkpoints
    from ragpipeline import __main__ as cli
    assert cli._source_slug(
        "https://en.wikipedia.org/wiki/RF_engineering") == \
        "en-wikipedia-org-wiki-rf-engineering"
    assert cli._source_slug(
        "https://www.microwaves101.com/encyclopedia") == \
        "microwaves101-com-encyclopedia"
    assert cli._source_slug("https://example.com") == "example-com"
    assert cli._source_slug("https://example.com/a/b") == "example-com-a-b"


def test_cli_ingest_youtube_handle_url_slug(tmp_path, monkeypatch):
    from ragpipeline import __main__ as cli
    import ragpipeline.fetchers.youtube as yt_mod
    import ragpipeline.flow as flow_mod

    calls = {}
    monkeypatch.setattr(yt_mod, "fetch_youtube",
                        lambda **kw: calls.update(kw) or [_doc()])
    monkeypatch.setattr(flow_mod, "run_source",
                        lambda docs, cfg, data_dir, slug, **kw:
                        calls.update(run=(slug, len(docs))))
    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: None)

    cfg_path = _cfg(tmp_path)
    cli.main(["ingest-youtube", "@W2AEW",
              "--max-videos", "3", "--config", str(cfg_path)])
    assert calls["bronze_root"].name == "yt-w2aew"
    assert calls["run"][0] == "yt-w2aew"
    assert calls["source"] == "yt-w2aew"


def test_zero_doc_commands_return_false(tmp_path, monkeypatch, capsys):
    # cmd_collect counts a False return as a failure: a source that
    # fetched nothing must not report "ok"
    import argparse
    from ragpipeline import __main__ as cli
    import ragpipeline.fetchers.sitemap as sm_mod
    import ragpipeline.fetchers.youtube as yt_mod

    monkeypatch.setattr(sm_mod, "crawl_site", lambda *a, **kw: [])
    monkeypatch.setattr(yt_mod, "fetch_youtube", lambda **kw: [])
    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: None)
    cfg = _cfg(tmp_path)

    def ns(**kw):
        return argparse.Namespace(config=str(cfg), **kw)

    assert cli.cmd_crawl(ns(url="https://a.example.com/x",
                            max_pages=5, delay=0)) is False
    assert cli.cmd_ingest_youtube(ns(urls=["@w2aew"], channel="",
                                     max_videos=3)) is False
    out = capsys.readouterr().out
    assert "no pages fetched" in out
    assert "no transcripts fetched" in out


def test_cli_ingest_video(tmp_path, monkeypatch):
    """A folder input ingests only video files; verify fixes flow to the doc."""
    from ragpipeline import __main__ as cli
    import ragpipeline.fetchers.video as vid_mod
    import ragpipeline.stages.verify as ver_mod
    import ragpipeline.flow as flow_mod
    vids = tmp_path / "videos"
    vids.mkdir()
    (vids / "a talk.mp4").write_bytes(b"x")
    (vids / "notes.txt").write_text("x", encoding="utf-8")
    seen = {}

    def fake_fetch(p, source, **kw):
        from ragpipeline.models import Document
        seen["fetch"] = (p.name, source)
        return Document(doc_id=f"vid-{source}", source=source, title=p.stem,
                        text="raw speech", url=None, collected_at="t")

    def fake_verify(text, llm):
        seen["verify"] = text
        return "fixed speech", 2

    monkeypatch.setattr(vid_mod, "fetch_video", fake_fetch)
    monkeypatch.setattr(ver_mod, "verify_transcript", fake_verify)
    monkeypatch.setattr(flow_mod, "run_source",
                        lambda docs, cfg, dd, slug, **kw: seen.update(
                            run=(slug, docs[0].text,
                                 getattr(docs[0], "fixes_count", None))))
    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: None)
    cli.main(["ingest-video", "--path", str(vids),
              "--config", str(_cfg(tmp_path))])
    assert seen["fetch"] == ("a talk.mp4", "vid-a-talk")
    assert seen["verify"] == "raw speech"
    assert seen["run"] == ("vid-a-talk", "fixed speech", 2)


def test_cli_ingest_youtube_stt_flag(tmp_path, monkeypatch):
    """--stt switches youtube from captions to whisper over downloaded
    audio: fetch gets stt_model and the DAG lights the stt path."""
    from ragpipeline import __main__ as cli
    import ragpipeline.fetchers.youtube as yt_mod
    import ragpipeline.flow as flow_mod
    import ragpipeline.llm as llm_mod

    calls = {}
    monkeypatch.setattr(yt_mod, "fetch_youtube",
                        lambda **kw: calls.update(kw) or [_doc()])
    monkeypatch.setattr(flow_mod, "run_source",
                        lambda docs, cfg, root, slug, embedder=None, **kw:
                        calls.setdefault("run", (slug, len(docs))))

    class FakeLLM:
        def __init__(self, cfg):
            pass

        def chat_json(self, system, user, max_tokens=300):
            return {"corrections": []}

    monkeypatch.setattr(llm_mod, "LLMClient", FakeLLM)
    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: None)
    cfg_path = _cfg(tmp_path)
    cli.main(["ingest-youtube", "--stt",
              "https://www.youtube.com/watch?v=abc123def45",
              "--config", str(cfg_path)])
    assert calls["stt_model"], "whisper model must reach the fetcher"
    assert calls["run"][0] == "yt-abc123def45"
