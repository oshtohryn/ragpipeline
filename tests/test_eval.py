"""Tests for scripts/eval_retrieval.py (imported via sys.path, like secret_scan)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_retrieval as ev  # noqa: E402


def test_metrics():
    assert ev.hit_at_1([1, None, 2]) == 1 / 3
    assert ev.hit_at_k([1, None, 5], 3) == 1 / 3  # only rank 1 is <= 3
    assert ev.mrr([1, None, 2]) == (1.0 + 0.0 + 0.5) / 3
    assert ev.mrr([None, None]) == 0.0


def test_load_questions(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text('{"q": "a", "relevant": ["x"]}\n\n{"q": "b", "relevant": []}\n')
    qs = ev.load_questions(p)
    assert len(qs) == 2 and qs[0]["q"] == "a"


def test_load_questions_bad_line(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text('{"q": "a", "relevant": []}\nnot json\n')
    try:
        ev.load_questions(p)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "2" in str(e)


def test_evaluate_on_tmp_store(tmp_path):
    """End-to-end: store two chunks with FTS, then evaluate one question."""
    import lancedb
    from tests.test_store import FakeEmbedder, _chunk, _cls
    from ragpipeline.store import store_records

    db_path = tmp_path / "store.lance"
    chunks = [_chunk(0, "skin depth describes current crowding near the surface"),
              _chunk(1, "resistance rises with frequency in conductors")]
    store_records(chunks,
                  [_cls(0, "concept", 0.4, "skin depth"),
                   _cls(1, "argument", 0.3, "resistance")],
                  FakeEmbedder(), db_path)
    questions = [{"q": "skin depth", "relevant": ["b-c00000", "b-c00001"]}]
    res = ev.evaluate(db_path, FakeEmbedder(), questions, k=2)
    assert res["n"] == 1
    assert res["mode"] == "hybrid"
    assert res["hit@2"] == 1.0
    assert res["latency_ms_mean"] >= 0.0


def test_evaluate_missing_chunk_ids_are_misses(tmp_path):
    """Stale eval files: relevant ids that no longer exist score as misses."""
    from tests.test_store import FakeEmbedder, _chunk, _cls
    from ragpipeline.store import store_records

    db_path = tmp_path / "store.lance"
    chunks = [_chunk(0, "only chunk about impedance matching")]
    store_records(chunks, [_cls(0, "concept", 0.4, "impedance")],
                  FakeEmbedder(), db_path)
    questions = [{"q": "impedance", "relevant": ["gone-c99999"]}]
    res = ev.evaluate(db_path, FakeEmbedder(), questions, k=1)
    assert res["hit@1"] == 0.0
    assert res["mrr"] == 0.0


def test_eval_main_end_to_end(tmp_path, monkeypatch, capsys):
    """main() with a temp config, eval file, and fake embedder: runs,
    prints the report, exits 0 at fail-under 0 — the harness itself is
    covered by CI without a model or corpus."""
    from ragpipeline import __main__ as cli
    from tests.test_store import FakeEmbedder, _chunk, _cls
    from ragpipeline.store import store_records

    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: FakeEmbedder())
    slug_dir = tmp_path / "data" / "mini"
    (slug_dir / "gold").mkdir(parents=True)
    db_path = tmp_path / "store.lance"
    chunks = [_chunk(0, "skin depth describes current crowding near the surface"),
              _chunk(1, "resistance rises with frequency in conductors")]
    store_records(chunks,
                  [_cls(0, "concept", 0.4, "skin depth"),
                   _cls(1, "argument", 0.3, "resistance")],
                  FakeEmbedder(), db_path)
    db_path.rename(slug_dir / "gold" / "store.lance")

    evals_dir = tmp_path / "evals"
    evals_dir.mkdir()
    (evals_dir / "mini.jsonl").write_text(
        '{"q": "skin depth", "relevant": ["b-c00000"]}\n', encoding="utf-8")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"llm_url: http://fake/v1\nllm_model: m\nembed_model: fake\n"
        f"data_dir: {tmp_path / 'data'}\n", encoding="utf-8")

    rc = ev.main(["mini", "--config", str(cfg_path), "--fail-under", "0.0",
                  "--evals-dir", str(evals_dir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "hit@1" in out and "mrr" in out and "mode:" in out
