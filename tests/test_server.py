"""Process-UI server: index, graph spec, SSE replay, trigger, analytics."""

import os

import pytest
from fastapi.testclient import TestClient

from ragpipeline.events import EventBus
from ragpipeline.server import create_app


@pytest.fixture(autouse=True)
def _hermetic_config(tmp_path, monkeypatch):
    """Fresh checkouts have no config.yaml (gitignored): point the
    server's config lookup at a minimal temp file so endpoint tests
    never depend on local setup."""
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "llm_url: http://127.0.0.1:9/v1\nllm_model: fake\n"
        "embed_model: fake\ndata_dir: .\n", encoding="utf-8")
    monkeypatch.setenv("RAGPIPELINE_CONFIG", str(cfg))


def _client(bus=None):
    return TestClient(create_app(bus=bus or EventBus()))


def test_index_serves_ui_and_graph_has_cycle():
    c = _client()
    r = c.get("/")
    assert "<svg" in r.text and "EventSource" in r.text
    g = c.get("/api/graph").json()
    ids = {n["id"] for n in g["nodes"]}
    assert {"fetch", "stt", "verify", "chunk", "store"} <= ids
    assert any(e["from"] == "verify" and e["to"] == "verify"
               for e in g["edges"]), "verify re-proof cycle must be drawn"


def test_events_replays_ring_for_late_joiners():
    bus = EventBus()
    bus.publish({"stage": "fetch", "state": "done"})
    bus.publish({"kind": "log", "level": "INFO", "line": "hello"})
    body = _client(bus).get("/api/events?max_events=2").text
    assert '"stage": "fetch"' in body
    assert "hello" in body


def test_trigger_builds_argv_and_spawns_child(monkeypatch):
    # runs happen in a child process: models load there and are reclaimed
    # when it exits, so the long-lived server never accumulates them
    import subprocess as sp
    seen = {}

    class FakeProc:
        stdout = []

        def wait(self):
            return 0

    def fake_popen(argv, **kw):
        seen["argv"] = argv
        seen["env"] = kw.get("env") or {}
        return FakeProc()

    monkeypatch.setattr(sp, "Popen", fake_popen)
    c = _client()
    r = c.post("/api/trigger", json={
        "cmd": "ingest-video",
        "params": {"path": "./videos", "whisper_model": "small"}})
    assert r.json()["started"] is True
    # argv = [interpreter, -m, ragpipeline, <cmd>…]
    assert seen["argv"][3:6] == ["ingest-video", "--path", "./videos"]
    assert "--whisper-model" in seen["argv"] and "small" in seen["argv"]
    assert seen["env"]["RAGPIPELINE_EVENTS_STDOUT"] == "1"


def test_trigger_rejects_unknown_cmd():
    c = _client()
    r = c.post("/api/trigger", json={"cmd": "nope"})
    assert r.json()["started"] is False


def test_analytics_empty_dir(tmp_path):
    c = TestClient(create_app(bus=EventBus(), data_dir=tmp_path))
    assert c.get("/api/analytics").json() == {"stores": []}


def test_store_raw_lists_bronze_originals(tmp_path):
    """The original fetched document (pre-chunk, pre-verify) is readable."""
    import json

    root = tmp_path / "src1" / "bronze" / "transcripts"
    root.mkdir(parents=True)
    (root / "v1").write_text(
        json.dumps({"text": "привіт"}, ensure_ascii=False), encoding="utf-8")
    c = TestClient(create_app(bus=EventBus(), data_dir=tmp_path))
    j = c.get("/api/store/src1/raw").json()
    assert j["raw"][0]["path"] == os.path.join("transcripts", "v1")
    assert "привіт" in j["raw"][0]["text"]


def test_ask_answers_in_both_languages(monkeypatch):
    """Ask closes the LLM loop: one call, two answers (uk + en)."""
    import ragpipeline.llm as llm_mod
    import ragpipeline.store as store_mod

    class FakeLLM:
        def __init__(self, cfg):
            pass

        def chat_json(self, system, user, max_tokens=300):
            return {"uk": "так", "en": "yes"}

    monkeypatch.setattr(llm_mod, "LLMClient", FakeLLM)
    monkeypatch.setattr(store_mod, "build_embedder", lambda *a, **k: None)
    monkeypatch.setattr(store_mod, "search_hybrid", lambda db, emb, q, k=3: [])
    c = _client()
    j = c.get("/api/ask?store=src1&q=привіт").json()
    assert j["answer"] == {"uk": "так", "en": "yes"}


def test_ask_finishes_run_on_llm_answer(monkeypatch):
    """Finish node: running while the LLM call is in flight, done once
    the answer reaches the ask-a-store box."""
    import ragpipeline.llm as llm_mod
    import ragpipeline.store as store_mod
    from ragpipeline.events import EventBus

    class FakeLLM:
        def __init__(self, cfg):
            pass

        def chat_json(self, system, user, max_tokens=300):
            return {"uk": "так", "en": "yes"}

    monkeypatch.setattr(llm_mod, "LLMClient", FakeLLM)
    monkeypatch.setattr(store_mod, "build_embedder", lambda *a, **k: None)
    monkeypatch.setattr(store_mod, "search_hybrid", lambda db, emb, q, k=3: [])
    b = EventBus()
    _client(bus=b).get("/api/ask?store=src1&q=привіт")
    states = [(e["stage"], e["state"]) for e in b._ring
              if e.get("stage") == "finish"]
    assert states == [("finish", "running"), ("finish", "done")]


def test_ask_survives_llm_outage(monkeypatch):
    """llama-server down must not sink the ask: context still returned."""
    import ragpipeline.llm as llm_mod
    import ragpipeline.store as store_mod

    class DeadLLM:
        def __init__(self, cfg):
            pass

        def chat_json(self, system, user, max_tokens=300):
            raise RuntimeError("connection refused")

    monkeypatch.setattr(llm_mod, "LLMClient", DeadLLM)
    monkeypatch.setattr(store_mod, "build_embedder", lambda *a, **k: None)
    monkeypatch.setattr(store_mod, "search_hybrid", lambda db, emb, q, k=3: [])
    c = _client()
    j = c.get("/api/ask?store=src1&q=x").json()
    assert j["answer"] is None and "context" in j


def _make_store(tmp_path, slug, rows):
    """Minimal LanceDB store with just the columns quality/entities read."""
    import lancedb

    root = tmp_path / slug / "gold"
    root.mkdir(parents=True)
    lancedb.connect(str(root / "store.lance")).create_table("chunks", data=rows)
    return tmp_path


def test_quality_ranks_good_source_above_bad(tmp_path):
    good = [{"chunk_id": f"g-c{i}", "kind": "argument", "score": 0.9,
             "text": "x" * 300, "source": "good.example.com", "fixes_count": 0}
            for i in range(5)]
    bad = [{"chunk_id": f"b-c{i}", "kind": "concept", "score": 0.2,
            "text": "short", "source": "bad.example.com", "fixes_count": 3}
           for i in range(5)]
    _make_store(tmp_path, "s1", good + bad)
    j = TestClient(create_app(bus=EventBus(), data_dir=tmp_path)) \
        .get("/api/quality").json()
    srcs = {s["source"]: s for s in j["sources"]}
    assert srcs["good.example.com"]["band"] == "high"
    assert srcs["bad.example.com"]["band"] == "low"
    assert j["sources"][0]["source"] == "good.example.com"   # sorted by trust


def test_entities_cooccurrence_and_source_detail(monkeypatch, tmp_path):
    import ragpipeline.llm as llm_mod

    rows = [
        {"chunk_id": "s1-c0", "kind": "argument", "score": 0.9,
         "text": "Ada Lovelace worked with Charles Babbage on the "
                 "analytical engine.", "source": "bio.example.com",
         "fixes_count": 0},
        {"chunk_id": "s1-c1", "kind": "concept", "score": 0.8,
         "text": "Charles Babbage designed the difference engine.",
         "source": "bio.example.com", "fixes_count": 0},
    ]
    _make_store(tmp_path, "s1", rows)

    class FakeLLM:
        def __init__(self, cfg):
            pass

        def chat_json(self, system, user, max_tokens=300):
            return [{"n": 1, "entities": ["Ada Lovelace", "Charles Babbage"]},
                    {"n": 2, "entities": ["Charles Babbage", "difference engine"]}]

    monkeypatch.setattr(llm_mod, "LLMClient", FakeLLM)
    c = TestClient(create_app(bus=EventBus(), data_dir=tmp_path))
    j = c.get("/api/entities/s1").json()
    names = {n["name"]: n for n in j["nodes"]}
    assert names["Charles Babbage"]["count"] == 2          # mentioned twice
    edges = {(e["a"], e["b"]) for e in j["edges"]}
    assert ("Ada Lovelace", "Charles Babbage") in edges    # same chunk -> link
    ada = names["Ada Lovelace"]
    assert ada["chunks"][0]["chunk_id"] == "s1-c0"         # click detail:
    assert ada["chunks"][0]["source"] == "bio.example.com"  # where it came from


def test_entities_degrade_without_llm(monkeypatch, tmp_path):
    import ragpipeline.llm as llm_mod
    from ragpipeline import server as server_mod

    _make_store(tmp_path, "s1", [
        {"chunk_id": "s1-c0", "kind": "argument", "score": 0.9,
         "text": "some passage", "source": "x.example.com", "fixes_count": 0}])

    class DeadLLM:
        def __init__(self, cfg):
            pass

        def chat_json(self, *a, **k):
            raise RuntimeError("connection refused")

    monkeypatch.setattr(llm_mod, "LLMClient", DeadLLM)
    server_mod._ENTITY_CACHE.clear()   # never cache a degraded answer
    c = TestClient(create_app(bus=EventBus(), data_dir=tmp_path))
    j = c.get("/api/entities/s1").json()
    assert j["nodes"] == [] and "LLM unavailable" in j["error"]


def test_slug_traversal_is_rejected(tmp_path):
    """URL-supplied slugs cannot escape the data dir (loopback-only server,
    but defense in depth). Encoded slashes never match a route (404);
    single-segment '..' reaches the handler and the guard empties it."""
    from ragpipeline.server import _safe_slug_root

    assert _safe_slug_root("..", tmp_path) is None
    assert _safe_slug_root("../x", tmp_path) is None
    assert _safe_slug_root("ok-slug", tmp_path) == (tmp_path / "ok-slug").resolve()

    c = TestClient(create_app(bus=EventBus(), data_dir=tmp_path))
    r1 = c.get("/api/store/..%2f..%2fetc")
    assert r1.status_code == 404 or r1.json().get("records") == []
    assert c.get("/api/entities/%2e%2e").json()["nodes"] == []
    r3 = c.get("/api/store/..%2f..%2fetc/raw")
    assert r3.status_code == 404 or r3.json().get("raw") == []
