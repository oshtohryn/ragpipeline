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
    monkeypatch.setattr(cli, "build_embedder", lambda name: None)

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
    monkeypatch.setattr(cli, "build_embedder", lambda name: None)

    cfg_path = _cfg(tmp_path)
    cli.main(["ingest-stackexchange",
              "--site", "ham.stackexchange.com", "--tagged", "antenna",
              "--config", str(cfg_path)])
    assert "no" in capsys.readouterr().out.lower()