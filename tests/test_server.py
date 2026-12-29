"""Process-UI server: index, graph spec, SSE replay, trigger, analytics."""

from fastapi.testclient import TestClient

from ragpipeline.events import EventBus
from ragpipeline.server import create_app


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
