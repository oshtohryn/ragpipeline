"""In-process event bus for the process-visibility UI.

Flow stages and CLI commands publish small dicts (`{stage, state, ...}`);
the SSE endpoint fans them out to live browser subscribers. A bounded ring
buffer keeps the last events so a late joiner (or a reconnecting tab) can
resume with `replay(last_id)` instead of missing everything between.

A slow subscriber never blocks the pipeline: its queue is capped and full
queues drop events — the client resyncs via Last-Event-ID.
"""
import json
import logging
import time
import queue
import threading
from collections import deque

SUB_QUEUE = 200
# Set by main() when RAGPIPELINE_EVENTS_STDOUT=1: the process is a child of
# the UI server, so events travel back as stdout JSON lines instead of an
# in-process fan-out (memory then dies with the child, not the server).
STDOUT_MODE = False


class EventBus:
    def __init__(self, capacity: int = 500):
        self._ring: deque = deque(maxlen=capacity)
        self._subs: list[queue.Queue] = []
        self._seq = 0
        self._lock = threading.Lock()
        self._t0: dict[str, float] = {}

    def publish(self, event: dict) -> int:
        """Assign an id, keep it in the ring, fan out to subscribers."""
        # Stamp real elapsed time onto done events: a tab that reloads
        # mid-run misses the running event, and UI-side clocks then report
        # "done · 0s". Cached stages never emit running, so they honestly
        # report 0s. Stamped before the stdout print so child runs carry it.
        state = event.get("state")
        if state == "running":
            self._t0[event.get("stage", "")] = time.time()
        elif state == "done" and "secs" not in event:
            t0 = self._t0.pop(event.get("stage", ""), None)
            event["secs"] = 0 if t0 is None else max(0, round(time.time() - t0))
        if STDOUT_MODE:
            try:
                print(json.dumps(event), flush=True)
            except Exception:
                pass  # stdout must never sink a run
        with self._lock:
            self._seq += 1
            event["id"] = self._seq
            self._ring.append(dict(event))
            for q in list(self._subs):
                try:
                    q.put_nowait(dict(event))
                except queue.Full:
                    pass  # slow subscriber drops; it resyncs on reconnect
        return event["id"]

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=SUB_QUEUE)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def replay(self, last_id: int) -> list[dict]:
        """Ring events newer than `last_id` (late joiners / resume)."""
        return [e for e in self._ring if e["id"] > last_id]


class BusLogHandler(logging.Handler):
    """Mirror log records into the bus so the UI log pane shows stdout."""

    def __init__(self, bus: EventBus):
        super().__init__()
        self.bus = bus

    def emit(self, record: logging.LogRecord) -> None:
        try:
            stamp = time.strftime("%H:%M:%S", time.localtime(record.created))
            self.bus.publish({"kind": "log", "level": record.levelname,
                              "time": stamp, "line": record.getMessage()})
        except Exception:
            pass  # the log pane must never sink a pipeline run


bus = EventBus()


def emit(stage: str, state: str, **detail) -> int:
    """Convenience publish for stage transitions from flow/commands."""
    event = {"stage": stage, "state": state}
    event.update(detail)
    return bus.publish(event)
