"""Event bus: fan-out to subscribers + bounded ring for late joiners."""
import logging

from ragpipeline.events import BusLogHandler, EventBus


def test_publish_fans_out_with_ids():
    bus = EventBus()
    q1 = bus.subscribe()
    q2 = bus.subscribe()
    eid = bus.publish({"stage": "fetch", "state": "done"})
    assert eid >= 1
    e1 = q1.get_nowait()
    e2 = q2.get_nowait()
    assert e1["id"] == e2["id"] == eid
    assert e1["stage"] == "fetch" and e1["state"] == "done"


def test_replay_serves_late_joiners_and_caps_ring():
    bus = EventBus(capacity=3)
    for i in range(5):
        bus.publish({"n": i})
    assert [e["n"] for e in bus.replay(0)] == [2, 3, 4]
    assert [e["n"] for e in bus.replay(3)] == [3, 4]


def test_slow_subscriber_drops_instead_of_blocking():
    bus = EventBus()
    q = bus.subscribe()
    for i in range(300):
        bus.publish({"n": i})          # subscriber never reads
    assert q.qsize() == 200            # bounded: full queue drops, no block
    assert q.get_nowait()["n"] == 0


def test_log_handler_mirrors_records_into_bus():
    bus = EventBus()
    q = bus.subscribe()
    log = logging.getLogger("bus-test-mirror")
    log.handlers.clear()
    log.addHandler(BusLogHandler(bus))
    log.setLevel(logging.INFO)
    log.info("hello from a stage")
    ev = q.get_nowait()
    assert ev["kind"] == "log"
    assert "hello from a stage" in ev["line"]
