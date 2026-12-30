"""Tests for scripts/eval_answer.py (imported via sys.path, like test_eval)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_answer as ea


class FakeJudgeClient:
    """Answer prompt → {"answer": ...}; judge prompt → score pair."""

    def __init__(self, answer="Skin depth is the layer current crowds into.",
                 faithful=1.0, relevant=1.0, fail_answer=False):
        self.answer = answer
        self.faithful = faithful
        self.relevant = relevant
        self.fail_answer = fail_answer
        self.calls = 0

    def chat_json(self, system, user, max_tokens=300):
        self.calls += 1
        if "evaluator" in system.lower():
            return {"faithful": self.faithful, "relevant": self.relevant}
        if self.fail_answer:
            raise RuntimeError("llama-server down")
        return {"answer": self.answer}


def test_judge_parses_clamps_and_degrades():
    ctx, q = "context text", "the question"
    client = FakeJudgeClient(faithful=0.9, relevant=0.8)
    assert ea.judge_answer(ctx, q, "answer", client) == (0.9, 0.8)

    class Wild:
        def chat_json(self, system, user, max_tokens=300):
            return {"faithful": 5, "relevant": -1}

    assert ea.judge_answer(ctx, q, "a", Wild()) == (1.0, 0.0)  # clamped

    class Dead:
        def chat_json(self, system, user, max_tokens=300):
            raise RuntimeError("down")

    assert ea.judge_answer(ctx, q, "a", Dead()) == (0.0, 0.0)


def test_evaluate_end_to_end(tmp_path):
    """Store two chunks; a well-grounded answer scores faithful/relevant 1."""
    from ragpipeline.store import store_records
    from tests.test_store import FakeEmbedder, _chunk, _cls

    db_path = tmp_path / "store.lance"
    chunks = [_chunk(0, "skin depth describes current crowding near the surface"),
              _chunk(1, "resistance rises with frequency in conductors")]
    store_records(chunks,
                  [_cls(0, "concept", 0.4, "skin depth"),
                   _cls(1, "argument", 0.3, "resistance")],
                  FakeEmbedder(), db_path)
    questions = [{"q": "skin depth", "relevant": ["b-c00000"]}]
    client = FakeJudgeClient()
    res = ea.evaluate(db_path, FakeEmbedder(), questions, client, k=2)
    assert res["n"] == 1 and res["errors"] == 0
    assert res["faithful"] == 1.0 and res["relevant"] == 1.0
    assert client.calls == 2  # one answer call + one judge call


def test_evaluate_question_errors_score_zero(tmp_path):
    """A dead LLM scores the question 0 and the run still completes."""
    from ragpipeline.store import store_records
    from tests.test_store import FakeEmbedder, _chunk, _cls

    db_path = tmp_path / "store.lance"
    store_records([_chunk(0, "skin depth describes current crowding")],
                  [_cls(0, "concept", 0.4, "skin depth")],
                  FakeEmbedder(), db_path)
    questions = [{"q": "skin depth", "relevant": []},
                 {"q": "resistance", "relevant": []}]
    res = ea.evaluate(db_path, FakeEmbedder(), questions,
                      FakeJudgeClient(fail_answer=True), k=2)
    assert res["n"] == 2 and res["errors"] == 2
    assert res["faithful"] == 0.0
    assert all(r["error"] for r in res["rows"])


def test_main_fail_under_gate(tmp_path, monkeypatch, capsys):
    """main() gates on mean faithfulness: a mediocre judge exits 1 below
    its threshold and 0 above it — covered by CI without a model."""
    from ragpipeline import __main__ as cli
    from ragpipeline.store import store_records
    from tests.test_store import FakeEmbedder, _chunk, _cls

    monkeypatch.setattr(cli, "build_embedder", lambda *a, **k: FakeEmbedder())
    # main() imports LLMClient locally → patch at the source module
    monkeypatch.setattr("ragpipeline.llm.LLMClient",
                        lambda cfg: FakeJudgeClient(faithful=0.5))
    slug_dir = tmp_path / "data" / "mini"
    (slug_dir / "gold").mkdir(parents=True)
    db_path = tmp_path / "store.lance"
    store_records([_chunk(0, "skin depth describes current crowding")],
                  [_cls(0, "concept", 0.4, "skin depth")],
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

    rc = ea.main(["mini", "--config", str(cfg_path), "--fail-under", "0.9",
                  "--evals-dir", str(evals_dir)])
    out = capsys.readouterr().out
    assert rc == 1 and "FAIL" in out and "faithful: 0.500" in out

    rc = ea.main(["mini", "--config", str(cfg_path), "--fail-under", "0.4",
                  "--evals-dir", str(evals_dir)])
    assert rc == 0
