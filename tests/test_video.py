"""Video fetcher: local video files -> timestamped transcript Documents."""
import sys

from ragpipeline.fetchers.video import fetch_video


def test_fetch_video_formats_timestamped_transcript(tmp_path):
    v = tmp_path / "a talk.mp4"
    v.write_bytes(b"x")
    doc = fetch_video(v, "vid-a", stt=lambda p: [(0.0, "hello"), (65.0, "world")])
    assert doc.text.splitlines() == ["[00:00] hello", "[01:05] world"]
    assert doc.title == "a talk"
    assert doc.url is None
    assert doc.source == "vid-a"
    assert doc.collected_at


def test_fetch_video_missing_faster_whisper_raises(tmp_path, monkeypatch):
    v = tmp_path / "silent.mp4"
    v.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    try:
        fetch_video(v, "vid-s", model="large-v3")
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "large-v3" in str(exc)


def test_fetch_video_empty_speech_track_yields_empty_text(tmp_path):
    v = tmp_path / "silent.mp4"
    v.write_bytes(b"x")
    doc = fetch_video(v, "vid-s", stt=lambda p: [])
    assert doc.text == ""
