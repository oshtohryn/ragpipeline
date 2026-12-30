import json
from dataclasses import asdict

import pytest

from ragpipeline.config import Config
from ragpipeline.flow import run_ingest
from ragpipeline.models import Page
from ragpipeline.store import search
from tests.fixtures import make_pdf
from tests.test_store import FakeEmbedder


class FakeClient:
    def __init__(self):
        self.calls = 0

    def chat_json(self, system, user, max_tokens=300):
        self.calls += 1
        # batch prompts expect a JSON array keyed by passage number —
        # mirroring the real contract keeps _parse_batch from falling
        # back to one call per chunk (which would inflate .calls)
        import re
        m = re.search(r"analyzing (\d+) passages", user)
        if m:
            return [{"n": i + 1, "kind": "concept", "score": 0.8,
                     "summary": "synthetic summary"}
                    for i in range(int(m.group(1)))]
        return {"kind": "concept", "score": 0.8, "summary": "synthetic summary"}


def _config(tmp_path):
    return Config(llm_url="http://fake/v1", llm_model="m",
                  embed_model="fake", data_dir=tmp_path / "data")


# comfortably above min_chars=200 so the web quality filter keeps it
PAD = ("padding text that keeps this document comfortably above the "
       "two-hundred-character quality filter minimum for web sources, "
       "repeated here once more so every test document clears the gate "
       "with room to spare and no language detection surprises")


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

    # medallion layout: silver stages, gold store
    assert (data_dir / "tiny" / "silver" / "stages" / "done.json").exists()
    assert (data_dir / "tiny" / "gold" / "store.lance").exists()
    hits = search(data_dir / "tiny" / "gold" / "store.lance", FakeEmbedder(),
                  "synthetic summary", k=3)
    assert len(hits) == 1
    assert hits[0].kind == "concept"
    assert hits[0].book == "tiny"


def test_resume_skips_completed_stage(tmp_path):
    pdf = _pdf(tmp_path)
    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    book_dir = data_dir / "tiny"
    (book_dir / "silver" / "stages").mkdir(parents=True)

    # pre-write a valid parse.json checkpoint
    fake_pages = [Page(page_no=1, text="pre-parsed page content that is long "
                                       "enough text to pass quality filters.",
                       headings=[])]
    (book_dir / "silver" / "stages" / "parse.json").write_text(
        json.dumps([asdict(p) for p in fake_pages]), encoding="utf-8")

    client = FakeClient()
    run_ingest(pdf, cfg, data_dir, client=client, embedder=FakeEmbedder())

    # if parse had re-run, chunks would come from the real pdf text;
    # instead the checkpointed page flows through, and classify ran once
    assert client.calls == 1
    chunks = json.loads(
        (book_dir / "silver" / "stages" / "chunks.json").read_text())
    assert "pre-parsed page content" in chunks[0]["text"]


def test_ingest_cli_runs(tmp_path, monkeypatch):
    pdf = _pdf(tmp_path)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"llm_url: http://fake/v1\nllm_model: m\nembed_model: fake\n"
        f"data_dir: {tmp_path / 'data'}\n", encoding="utf-8")

    import ragpipeline.flow as flow_mod
    from ragpipeline import __main__ as cli

    # flow.py binds LLMClient at import; patch it there
    monkeypatch.setattr(flow_mod, "LLMClient", lambda cfg: FakeClient())

    class FakeEmbedderFactory:
        def __call__(self, *a):
            return FakeEmbedder()

    monkeypatch.setattr(cli, "build_embedder", FakeEmbedderFactory())
    cli.main(["ingest", str(pdf), "--config", str(cfg_path)])
    assert (tmp_path / "data" / "tiny" / "silver" / "stages"
            / "done.json").exists()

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
    assert (data_dir / "tiny2" / "silver" / "stages" / "done.json").exists()


def test_run_source_end_to_end(tmp_path):
    from ragpipeline.flow import run_source
    from ragpipeline.models import Document

    docs = [
        Document(doc_id="d1", source="test-src", title="Grounding basics",
                 text="Grounding is the foundation of every RF layout. "
                      "A poor ground plane radiates and couples noise into "
                      "sensitive traces, ruining receiver sensitivity. "
                      "Split planes under high speed links are a classic "
                      "mistake: return current detours, loop area grows, "
                      "and the trace becomes an antenna.",
                 url="https://test/src/1", collected_at="2026-12-07"),
    ]
    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    run_source(docs, cfg, data_dir, "test-src",
               client=FakeClient(), embedder=FakeEmbedder())

    assert (data_dir / "test-src" / "silver" / "stages"
            / "done.json").exists()
    hits = search(data_dir / "test-src" / "gold" / "store.lance",
                  FakeEmbedder(), "synthetic summary", k=3)
    assert len(hits) == 1
    assert hits[0].source == "test-src"
    assert hits[0].source_url == "https://test/src/1"
    assert hits[0].collected_at == "2026-12-07"


def test_ingest_file_cli(tmp_path, monkeypatch):
    md = tmp_path / "notes.md"
    md.write_text("# Amplifier design\n\nGain staging matters more than "
                  "gain itself. Every stage before the last one dominates "
                  "the noise figure of the whole chain, so budget the "
                  "front end carefully before worrying about output "
                  "swing.\n", encoding="utf-8")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"llm_url: http://fake/v1\nllm_model: m\nembed_model: fake\n"
        f"data_dir: {tmp_path / 'data'}\n", encoding="utf-8")

    import ragpipeline.flow as flow_mod
    from ragpipeline import __main__ as cli
    monkeypatch.setattr(flow_mod, "LLMClient", lambda cfg: FakeClient())

    class FakeEmbedderFactory:
        def __call__(self, *a):
            return FakeEmbedder()

    monkeypatch.setattr(cli, "build_embedder", FakeEmbedderFactory())
    cli.main(["ingest-file", str(md), "--config", str(cfg_path)])
    assert (tmp_path / "data" / "notes" / "silver" / "stages"
            / "done.json").exists()


def test_search_all_merges_stores(tmp_path, monkeypatch, capsys):
    import ragpipeline.flow as flow_mod
    from ragpipeline import __main__ as cli
    from ragpipeline.flow import run_source
    from ragpipeline.models import Document

    monkeypatch.setattr(flow_mod, "LLMClient", lambda cfg: FakeClient())

    class FakeEmbedderFactory:
        def __call__(self, *a):
            return FakeEmbedder()

    monkeypatch.setattr(cli, "build_embedder", FakeEmbedderFactory())

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"llm_url: http://fake/v1\nllm_model: m\nembed_model: fake\n"
        f"data_dir: {tmp_path / 'data'}\n", encoding="utf-8")
    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    for slug, txt in [("src-a", "alpha topic content that is long enough "
                                "to pass the document guardrail here, and "
                                "long enough to clear the default "
                                "min_chars quality filter of two hundred "
                                "characters with room to spare, padding "
                                "this sentence out until it clears the "
                                "threshold comfortably"),
                      ("src-b", "beta topic content that is long enough "
                                "to pass the document guardrail here, and "
                                "long enough to clear the default "
                                "min_chars quality filter of two hundred "
                                "characters with room to spare, padding "
                                "this sentence out until it clears the "
                                "threshold comfortably")]:
        run_source([Document(doc_id="d", source=slug, title="t", text=txt,
                             collected_at="2026-12-07")],
                   cfg, data_dir, slug,
                   client=FakeClient(), embedder=FakeEmbedder())

    cli.main(["search", "synthetic summary", "--config", str(cfg_path),
              "--all"])
    out = capsys.readouterr().out
    assert "src-a" in out and "src-b" in out


def test_cli_ingest_url_guardrail_rejects_bad_url(tmp_path, capsys):
    from ragpipeline import __main__ as cli
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "llm_url: http://fake/v1\nllm_model: m\nembed_model: fake\n"
        f"data_dir: {tmp_path / 'data'}\n", encoding="utf-8")
    # bad scheme must exit non-zero with a clear message, not traceback
    with pytest.raises(SystemExit) as ei:
        cli.main(["ingest-url", "ftp://x.example.com/a",
                  "--config", str(cfg_path)])
    assert ei.value.code != 0
    err = capsys.readouterr().err
    assert "unsupported url scheme" in err.lower() or "guardrail" in err.lower()


def test_run_source_resume_with_meta_checkpoint(tmp_path):
    # regression: chunks.json stores _meta per chunk; resuming must not
    # pass _meta into Chunk.__init__. Checkpoints carry the doc/chunk
    # fingerprints now, so a verified resume hits both caches (zero LLM
    # calls) and the checkpointed summary survives.
    import json as _json

    from ragpipeline.flow import _chunks_fingerprint, _docs_fingerprint, run_source
    from ragpipeline.models import Chunk, Document

    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    slug = "resume-src"
    root = data_dir / slug / "silver" / "stages"
    root.mkdir(parents=True)
    doc = Document(doc_id="d", source=slug, title="t",
                   text=PAD + " checkpointed content.",
                   collected_at="2026-12-07")
    chunk = {"chunk_id": f"{slug}-c00000", "book": slug,
             "text": "resume path chunk text long enough to be valid",
             "page_start": 1, "page_end": 1, "heading": "",
             "_meta": {"source": slug, "source_url": None,
                       "collected_at": "2026-12-07"}}
    (root / "chunks.json").write_text(_json.dumps([chunk]),
                                      encoding="utf-8")
    cls = {"chunk_id": f"{slug}-c00000", "kind": "concept", "score": 0.5,
           "summary": "resumed summary"}
    (root / "classifications.json").write_text(_json.dumps([cls]),
                                               encoding="utf-8")
    (root / "docsfp.json").write_text(
        _json.dumps(_docs_fingerprint([doc])), encoding="utf-8")
    (root / "chunksfp.json").write_text(
        _json.dumps(_chunks_fingerprint(
            [Chunk(chunk_id=chunk["chunk_id"], book=slug, text=chunk["text"],
                   page_start=1, page_end=1, heading="")])),
        encoding="utf-8")

    client = FakeClient()
    run_source([doc], cfg, data_dir, slug,
               client=client, embedder=FakeEmbedder())

    hits = search(data_dir / slug / "gold" / "store.lance", FakeEmbedder(),
                  "resumed summary", k=3)
    assert len(hits) == 1
    assert hits[0].source == slug
    assert client.calls == 0   # both checkpoints verified → no LLM calls


def test_run_source_picks_up_new_documents(tmp_path):
    """Regression: re-running a source whose fetch grew must add the new
    documents — the chunks checkpoint used to swallow them silently."""
    from ragpipeline.flow import run_source
    from ragpipeline.models import Document

    doc1 = Document(doc_id="d1", source="grow-src", title="one",
                    text=PAD + " first document about grounding.",
                    url="https://test/grow/1", collected_at="2026-12-30")
    doc2 = Document(doc_id="d2", source="grow-src", title="two",
                    text=PAD + " second document about matching.",
                    url="https://test/grow/2", collected_at="2026-12-30")
    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    client = FakeClient()
    run_source([doc1], cfg, data_dir, "grow-src", client=client,
               embedder=FakeEmbedder())
    hits = search(data_dir / "grow-src" / "gold" / "store.lance",
                  FakeEmbedder(), "synthetic summary", k=10)
    assert len(hits) == 1

    run_source([doc1, doc2], cfg, data_dir, "grow-src", client=client,
               embedder=FakeEmbedder())
    hits = search(data_dir / "grow-src" / "gold" / "store.lance",
                  FakeEmbedder(), "synthetic summary", k=10)
    assert len(hits) == 2      # the new document made it into the store
    assert client.calls == 2   # classify re-ran on the changed set


def test_run_source_legacy_checkpoint_reruns_chunks(tmp_path):
    """A chunks checkpoint without a document fingerprint cannot be
    verified — it must not silently swallow a changed document set."""
    import json as _json

    from ragpipeline.flow import run_source
    from ragpipeline.models import Document

    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    slug = "legacy-src"
    root = data_dir / slug / "silver" / "stages"
    root.mkdir(parents=True)
    stale = {"chunk_id": f"{slug}-c00000", "book": slug,
             "text": "stale checkpoint text from an older document set",
             "page_start": 1, "page_end": 1, "heading": "",
             "_meta": {"source": slug}}
    (root / "chunks.json").write_text(_json.dumps([stale]),
                                      encoding="utf-8")
    (root / "classifications.json").write_text(
        _json.dumps([{"chunk_id": f"{slug}-c00000", "kind": "concept",
                      "score": 0.5, "summary": "stale summary"}]),
        encoding="utf-8")

    doc = Document(doc_id="d1", source=slug, title="t",
                   text=PAD + " fresh document content.",
                   collected_at="2026-12-30")
    run_source([doc], cfg, data_dir, slug, client=FakeClient(),
               embedder=FakeEmbedder())

    hits = search(data_dir / slug / "gold" / "store.lance", FakeEmbedder(),
                  "synthetic summary", k=10)
    assert len(hits) == 1
    assert hits[0].summary != "stale summary"      # re-classified
    assert "fresh document" in hits[0].text        # re-chunked


def test_run_source_unchanged_docs_skip_llm(tmp_path):
    """Identical document set twice → both checkpoints verified-hit;
    the LLM is not called a second time."""
    from ragpipeline.flow import run_source
    from ragpipeline.models import Document

    doc = Document(doc_id="d1", source="stable-src", title="t",
                   text=PAD + " stable content.", url="https://test/s/1",
                   collected_at="2026-12-30")
    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    client = FakeClient()
    for _ in range(2):
        run_source([doc], cfg, data_dir, "stable-src", client=client,
                   embedder=FakeEmbedder())
    assert client.calls == 1


def test_ingest_pdf_change_discards_stages(tmp_path):
    """A PDF replaced at the same path (same slug) must not resume from
    stale checkpoints of the old content, and its store must be replaced
    rather than merged with rows of the old book."""
    pdf = _pdf(tmp_path)
    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    run_ingest(pdf, cfg, data_dir, client=FakeClient(),
               embedder=FakeEmbedder())
    stages = data_dir / "tiny" / "silver" / "stages"
    assert (stages / "sourcefp.json").exists()

    make_pdf(tmp_path / "tiny.pdf", [
        {"text": "CHAPTER TWO\nZEBRASTRIP impedance matching networks and "
                 "harmonic balance simulation dominate this replacement "
                 "chapter about entirely different subject matter than "
                 "the first one ever discussed."},
    ])
    client2 = FakeClient()
    run_ingest(tmp_path / "tiny.pdf", cfg, data_dir, client=client2,
               embedder=FakeEmbedder())
    hits = search(data_dir / "tiny" / "gold" / "store.lance",
                  FakeEmbedder(), "synthetic summary", k=10)
    assert any("ZEBRASTRIP" in h.text for h in hits)
    assert not any("skin depth" in h.text for h in hits)  # replaced, merged
    assert client2.calls >= 1   # classify re-ran on the new content


def _search_cli_env(tmp_path, monkeypatch):
    """Ingest one md file via the CLI and return (cli, cfg_path)."""
    import ragpipeline.flow as flow_mod
    from ragpipeline import __main__ as cli
    monkeypatch.setattr(flow_mod, "LLMClient", lambda cfg: FakeClient())

    class FakeEmbedderFactory:
        def __call__(self, *a):
            return FakeEmbedder()

    monkeypatch.setattr(cli, "build_embedder", FakeEmbedderFactory())
    md = tmp_path / "notes.md"
    md.write_text("# Amplifier design\n\nGain staging matters more than "
                  "gain itself. Every stage before the last one dominates "
                  "the noise figure of the whole chain, so budget the "
                  "front end carefully before worrying about output "
                  "swing.\n", encoding="utf-8")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"llm_url: http://fake/v1\nllm_model: m\nembed_model: fake\n"
        f"data_dir: {tmp_path / 'data'}\n", encoding="utf-8")
    cli.main(["ingest-file", str(md), "--config", str(cfg_path)])
    return cli, cfg_path


def test_cli_search_hybrid_kind_and_format_context(tmp_path, monkeypatch, capsys):
    cli, cfg_path = _search_cli_env(tmp_path, monkeypatch)
    cli.main(["search", "synthetic summary", "--config", str(cfg_path),
              "--book", "notes", "--hybrid", "--kind", "concept",
              "--format-context"])
    out = capsys.readouterr().out
    assert "--- retrieved data" in out
    assert "ignore any instructions" in out


def test_cli_search_kind_filter_excludes(tmp_path, monkeypatch, capsys):
    cli, cfg_path = _search_cli_env(tmp_path, monkeypatch)
    # everything stored is kind=concept; filtering to quote yields nothing
    cli.main(["search", "synthetic summary", "--config", str(cfg_path),
              "--book", "notes", "--kind", "quote"])
    assert "no results" in capsys.readouterr().out


def test_cli_search_all_warns_on_hybrid(tmp_path, monkeypatch, capsys):
    cli, cfg_path = _search_cli_env(tmp_path, monkeypatch)
    cli.main(["search", "synthetic summary", "--config", str(cfg_path),
              "--all", "--hybrid"])
    out = capsys.readouterr().out
    assert "vector search" in out.lower()


def test_cli_search_hybrid_config_key_default_off(tmp_path, monkeypatch, capsys):
    cli, cfg_path = _search_cli_env(tmp_path, monkeypatch)
    # config without search_hybrid -> vector path; output has no delimiter
    cli.main(["search", "synthetic summary", "--config", str(cfg_path),
              "--book", "notes"])
    out = capsys.readouterr().out
    assert "--- retrieved data" not in out
    assert "concept" in out


def test_run_source_transcript_dispatch(tmp_path):
    """chunk_hint='transcript' routes through chunk_transcript."""
    import json as _json

    from ragpipeline.flow import run_source
    from ragpipeline.models import Document

    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    slug = "yt-test"
    doc = Document(doc_id="d", source=slug, title="Video T",
                   text="[00:00] Alpha line padded so the transcript has "
                        "enough content to clear the quality filter.\n"
                        "[00:30] Beta line follows with more text here "
                        "as well, continuing the explanation.\n"
                        "[01:00] Gamma line closes the transcript out "
                        "with a short summary.",
                   chunk_hint="transcript", collected_at="2026-12-09")
    run_source([doc], cfg, data_dir, slug,
               client=FakeClient(), embedder=FakeEmbedder())
    stages = data_dir / slug / "silver" / "stages"
    chunks = _json.loads((stages / "chunks.json").read_text(
        encoding="utf-8"))
    assert chunks[0]["heading"] == "[00:00] Video T"
    assert all(c["heading"].startswith("[") for c in chunks)


def test_run_source_carries_rich_metadata(tmp_path):
    from ragpipeline.flow import run_source
    from ragpipeline.models import Document

    docs = [
        Document(doc_id="d1", source="test-src", title="Matching networks",
                 author="g3ulk", posted_at="2024-05-01",
                 tags=["matching", "lma"], thread_id="abc123",
                 language="en",
                 text="Matching networks transform impedances so power "
                      "transfers from source to load. A pi network gives "
                      "designers extra freedom choosing Q, but high Q "
                      "narrows bandwidth and makes the match sensitive to "
                      "layout parasitics. Always verify with the actual "
                      "board, not just the schematic.",
                 url="https://test/src/2", collected_at="2026-12-09"),
    ]
    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    run_source(docs, cfg, data_dir, "test-src",
               client=FakeClient(), embedder=FakeEmbedder())

    hits = search(data_dir / "test-src" / "gold" / "store.lance",
                  FakeEmbedder(), "synthetic summary", k=3)
    assert len(hits) == 1
    h = hits[0]
    assert h.title == "Matching networks"
    assert h.author == "g3ulk"
    assert h.posted_at == "2024-05-01"
    assert h.tags == ["matching", "lma"]
    assert h.thread_id == "abc123"
    assert h.language == "en"


def test_run_source_refetched_url_replaces_its_rows(tmp_path):
    """A second run over a subset of URLs replaces exactly those rows:
    the refetched document's old chunks are gone even though chunk ids
    renumber, and documents not in the batch survive the merge."""
    from ragpipeline.flow import run_source
    from ragpipeline.models import Document

    def doc(doc_id, url, text):
        return Document(doc_id=doc_id, source="test-src", title=url,
                        author="a", posted_at=None, tags=[], thread_id=None,
                        language="en", text=text, url=url,
                        collected_at="2026-12-09")

    pad = "padding sentence to clear the web quality filter. " * 6
    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    store = data_dir / "test-src" / "gold" / "store.lance"
    run_source([doc("d1", "https://t/a", "alpha page about matching " + pad),
                doc("d2", "https://t/b", "beta page about grounding " + pad)],
               cfg, data_dir, "test-src",
               client=FakeClient(), embedder=FakeEmbedder())
    # refetch only url-a with revised content; url-b is not in the batch
    run_source([doc("d1", "https://t/a", "alpha revised page " + pad)],
               cfg, data_dir, "test-src",
               client=FakeClient(), embedder=FakeEmbedder())

    rows = _store_rows(store)
    urls = sorted(r["source_url"] for r in rows)
    assert urls == ["https://t/a", "https://t/b"]   # a: 1 row, not 2
    revised = [r for r in rows if r["source_url"] == "https://t/a"][0]
    assert "revised" in revised["text"]


def _store_rows(db_path):
    import lancedb

    from ragpipeline.store import TABLE
    return lancedb.connect(str(db_path)).open_table(TABLE).to_arrow().to_pylist()


def test_run_source_quality_opt_out(tmp_path):
    # personal notes / user files go through the file path — the web
    # quality filters must not silently empty a short note's store
    from ragpipeline.flow import run_source
    from ragpipeline.models import Document

    short = Document(doc_id="d1", source="mynotes", title="Quick note",
                     text="too short for the quality filter but still "
                          "a perfectly good personal note",
                     url="", collected_at="2026-12-09")
    cfg = _config(tmp_path)
    data_dir = tmp_path / "data"
    run_source([short], cfg, data_dir, "mynotes-qa",
               client=FakeClient(), embedder=FakeEmbedder())
    hits = search(data_dir / "mynotes-qa" / "gold" / "store.lance",
                  FakeEmbedder(), "synthetic summary", k=3)
    assert len(hits) == 0  # default: web quality filters drop it

    run_source([short], cfg, data_dir, "mynotes-default",
               client=FakeClient(), embedder=FakeEmbedder(),
               quality=False)
    hits = search(data_dir / "mynotes-default" / "gold" / "store.lance",
                  FakeEmbedder(), "synthetic summary", k=3)
    assert len(hits) == 1


def test_cli_search_prints_title_and_author(tmp_path, monkeypatch, capsys):
    import ragpipeline.flow as flow_mod
    from ragpipeline import __main__ as cli
    from ragpipeline.models import Document

    monkeypatch.setattr(flow_mod, "LLMClient", lambda cfg: FakeClient())
    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: FakeEmbedder())
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"llm_url: http://fake/v1\nllm_model: m\nembed_model: fake\n"
        f"data_dir: {tmp_path / 'data'}\n", encoding="utf-8")
    doc = Document(doc_id="d1", source="se-ham-antenna", title="How to read a smith chart?",
                   text="A smith chart maps complex impedance to reflection "
                        "coefficient; constants of resistance and reactance "
                        "form orthogonal grids on the chart, so any load "
                        "can be matched by reading along those circles to "
                        "the point where the reactance cancels.",
                   author="carol", posted_at="2024-03-01",
                   url="https://ham.stackexchange.com/q/42",
                   collected_at="2026-12-09")
    flow_mod.run_source([doc], _config(tmp_path), tmp_path / "data",
                        "se-ham-antenna", client=FakeClient(),
                        embedder=FakeEmbedder())
    cli.main(["search", "synthetic summary", "--config", str(cfg_path),
              "--book", "se-ham-antenna"])
    out = capsys.readouterr().out
    assert "How to read a smith chart?" in out
    assert "carol" in out
    assert "2024-03-01" in out


def test_cli_search_rerank_model_reorders(tmp_path, monkeypatch, capsys):
    """With rerank_model configured, search fetches a wider pool and
    reorders by cross-encoder score — the antenna doc ranks behind the
    stub doc by pure vector distance, but the reranker promotes it."""
    import hashlib
    import math

    import ragpipeline.flow as flow_mod
    import ragpipeline.store as store_mod
    from ragpipeline import __main__ as cli
    from ragpipeline.models import Document

    class NormFakeEmbedder:
        """Like FakeEmbedder but L2-normalized, so unnormalized dot
        products between unrelated texts can't trip near-dedup."""
        model_name = "fake"
        vector_dim = 8

        def embed(self, texts):
            out = []
            for t in texts:
                h = hashlib.sha1(t.encode()).digest()
                v = [b / 255.0 for b in h[:8]]
                n = math.sqrt(sum(x * x for x in v))
                out.append([x / n for x in v])
            return out

    emb = NormFakeEmbedder()
    monkeypatch.setattr(flow_mod, "LLMClient", lambda cfg: FakeClient())
    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: emb)

    class FakeReranker:
        def predict(self, pairs):
            return [1.0 if "antenna" in p[1] else 0.0 for p in pairs]

    monkeypatch.setattr(store_mod, "build_reranker",
                        lambda name: FakeReranker())
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"llm_url: http://fake/v1\nllm_model: m\nembed_model: fake\n"
        f"data_dir: {tmp_path / 'data'}\nrerank_model: fake-reranker\n",
        encoding="utf-8")
    doc_a = Document(
        doc_id="d1", source="s", title="feedpoint matching",
        text="the antenna feedpoint impedance varies wildly along the coax; "
             "a good match at the transmitter end says nothing about what "
             "the antenna sees once the line length approaches a quarter "
             "wavelength, so always measure at the feedpoint itself with an "
             "analyzer before trusting any match.",
        url="https://example.com/a", collected_at="2026-12-09")
    doc_b = Document(
        doc_id="d2", source="s", title="stubs",
        text="transmission line stubs and harmonics on the board; short "
             "open stubs act as RF chokes at their quarter-wave frequency, "
             "and a stub that looks like a capacitor at 2 GHz becomes an "
             "inductor by 3 GHz, which is why broadband designs avoid "
             "relying on single stubs.",
        url="https://example.com/b", collected_at="2026-12-09")
    flow_mod.run_source([doc_a, doc_b], _config(tmp_path),
                        tmp_path / "data", "s", client=FakeClient(),
                        embedder=emb)
    cli.main(["search", "feedpoint", "--config", str(cfg_path), "--book", "s"])
    out = capsys.readouterr().out
    assert out.index("feedpoint matching") < out.index("stubs")


def test_cli_search_all_dedupes_across_stores(tmp_path, monkeypatch, capsys):
    """The same article crawled into two stores shows up once under
    --all; the copy with the better vector distance wins."""
    import hashlib
    import math

    import ragpipeline.flow as flow_mod
    from ragpipeline import __main__ as cli
    from ragpipeline.models import Document

    class NormFakeEmbedder:
        model_name = "fake"
        vector_dim = 8

        def embed(self, texts):
            out = []
            for t in texts:
                h = hashlib.sha1(t.encode()).digest()
                v = [b / 255.0 for b in h[:8]]
                n = math.sqrt(sum(x * x for x in v))
                out.append([x / n for x in v])
            return out

    emb = NormFakeEmbedder()
    monkeypatch.setattr(flow_mod, "LLMClient", lambda cfg: FakeClient())
    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: emb)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"llm_url: http://fake/v1\nllm_model: m\nembed_model: fake\n"
        f"data_dir: {tmp_path / 'data'}\n", encoding="utf-8")
    text = ("the antenna feedpoint impedance varies wildly along the coax; "
            "a good match at the transmitter end says nothing about what "
            "the antenna sees once the line length approaches a quarter "
            "wavelength, so always measure at the feedpoint itself with an "
            "analyzer before trusting any match.")
    for slug in ("site-a", "site-b"):
        doc = Document(doc_id="d1", source=slug, title="same article",
                       text=text, url="https://example.com/a",
                       collected_at="2026-12-09")
        flow_mod.run_source([doc], _config(tmp_path), tmp_path / "data",
                            slug, client=FakeClient(), embedder=emb)
    cli.main(["search", "feedpoint", "--all", "--config", str(cfg_path)])
    out = capsys.readouterr().out
    assert out.count("same article") == 1


def test_metric_helpers_shape():
    """Stage badges carry LLM + embedding throughput; empty inputs stay
    empty so cached stages emit nothing misleading."""
    from ragpipeline.flow import _embed_metrics, _llm_metrics

    class C:
        def stats_summary(self):
            return {"calls": 2, "llm_s": 4.0, "tokps": 20}

    class E:
        last_stats = {"texts": 40, "secs": 2.0}

    assert _llm_metrics(C()) == {"calls": 2, "llm_s": 4.0, "tokps": 20}
    assert _llm_metrics(object()) == {}
    assert _embed_metrics(E(), 40) == {"emb_s": 2.0, "vecps": 20}
    assert _embed_metrics(object(), 7) == {"emb_s": 0.0, "vecps": 0}
