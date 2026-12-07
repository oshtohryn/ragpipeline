import json
from dataclasses import asdict
from pathlib import Path

from ragpipeline.config import Config
from ragpipeline.flow import run_ingest
from ragpipeline.models import Page
from ragpipeline.store import search
from tests.fixtures import make_pdf
from tests.test_llm import FakeTransport, _resp
from tests.test_store import FakeEmbedder


class FakeClient:
    def __init__(self):
        self.calls = 0

    def chat_json(self, system, user, max_tokens=300):
        self.calls += 1
        return {"kind": "concept", "score": 0.8, "summary": "synthetic summary"}


def _config(tmp_path):
    return Config(llm_url="http://fake/v1", llm_model="m",
                  embed_model="fake", data_dir=tmp_path / "data")


def _pdf(tmp_path):
    return make_pdf(tmp_path / "tiny.pdf", [
        {"text": "CHAPTER ONE\nSkin depth describes how RF current distributes "
                  "itself near the surface of a conductor at high frequencies, "
                  "and it matters for losses in every RF layout."},
    ])


def test_flow_end_to_end_synthetic(tmp_path):
    pdf = _pdf(tmp_path)
    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    run_ingest(pdf, cfg, data_dir, client=FakeClient(), embedder=FakeEmbedder())

    assert (data_dir / "tiny" / "stages" / "done.json").exists()
    hits = search(data_dir / "tiny" / "store.lance", FakeEmbedder(),
                  "synthetic summary", k=3)
    assert len(hits) == 1
    assert hits[0].kind == "concept"
    assert hits[0].book == "tiny"


def test_resume_skips_completed_stage(tmp_path):
    pdf = _pdf(tmp_path)
    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    book_dir = data_dir / "tiny"
    (book_dir / "stages").mkdir(parents=True)

    # pre-write a valid parse.json checkpoint
    fake_pages = [Page(page_no=1, text="pre-parsed page content that is long "
                                       "enough to not be sparse at all.",
                       headings=[], sparse=False)]
    (book_dir / "stages" / "parse.json").write_text(
        json.dumps([asdict(p) for p in fake_pages]), encoding="utf-8")

    client = FakeClient()
    run_ingest(pdf, cfg, data_dir, client=client, embedder=FakeEmbedder())

    # if parse had re-run, chunks would come from the real pdf text;
    # instead the checkpointed page flows through, and classify ran once
    assert client.calls == 1
    chunks = json.loads((book_dir / "stages" / "chunks.json").read_text())
    assert "pre-parsed page content" in chunks[0]["text"]


def test_ingest_cli_runs(tmp_path, monkeypatch):
    pdf = _pdf(tmp_path)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"llm_url: http://fake/v1\nllm_model: m\nembed_model: fake\n"
        f"data_dir: {tmp_path / 'data'}\n", encoding="utf-8")

    from ragpipeline import __main__ as cli
    import ragpipeline.flow as flow_mod

    # flow.py binds LLMClient at import; patch it there
    monkeypatch.setattr(flow_mod, "LLMClient", lambda cfg: FakeClient())

    class FakeEmbedderFactory:
        def __call__(self, name):
            return FakeEmbedder()

    monkeypatch.setattr(cli, "build_embedder", FakeEmbedderFactory())
    cli.main(["ingest", str(pdf), "--config", str(cfg_path)])
    assert (tmp_path / "data" / "tiny" / "stages" / "done.json").exists()

    # search subcommand through the CLI as well
    cli.main(["search", "synthetic summary", "--config", str(cfg_path),
              "--book", "tiny", "--k", "3"])

def test_flow_tiny_pdf_completes(tmp_path):
    # 1-page PDF with no usable text: whole pipeline must not crash
    # (a zero-page PDF cannot exist — pymupdf refuses to save one)
    import pymupdf
    tiny = tmp_path / "tiny2.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(tiny)
    doc.close()
    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    run_ingest(tiny, cfg, data_dir, client=FakeClient(), embedder=FakeEmbedder())
    assert (data_dir / "tiny2" / "stages" / "done.json").exists()
