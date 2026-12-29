"""Process-UI server: index, graph spec, SSE replay, trigger, analytics."""
import time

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


def test_trigger_builds_argv_and_runs_in_thread(monkeypatch):
    from ragpipeline import __main__ as cli
    seen = []
    monkeypatch.setattr(cli, "main", lambda argv: seen.append(argv))
    c = _client()
    r = c.post("/api/trigger", json={
        "cmd": "ingest-video",
        "params": {"path": "./videos", "whisper_model": "small"}})
    assert r.json()["started"] is True
    for _ in range(100):
        if seen:
            break
        time.sleep(0.02)
    assert seen and seen[0][:3] == ["ingest-video", "--path", "./videos"]
    assert "--whisper-model" in seen[0] and "small" in seen[0]


def test_trigger_rejects_unknown_cmd():
    c = _client()
    r = c.post("/api/trigger", json={"cmd": "nope"})
    assert r.json()["started"] is False


def test_analytics_empty_dir(tmp_path):
    c = TestClient(create_app(bus=EventBus(), data_dir=tmp_path))
    assert c.get("/api/analytics").json() == {"stores": []}
