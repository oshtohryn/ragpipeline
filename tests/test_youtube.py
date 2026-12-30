"""YouTube transcript fetcher — injectable lister/transcript_fetcher."""
import json

import pytest

from ragpipeline.fetchers.youtube import fetch_youtube
from ragpipeline.models import VideoMeta

VIDS = [
    VideoMeta(video_id="vid1", title="RF Basics 101",
              url="https://www.youtube.com/watch?v=vid1",
              author="@sigfpe", posted_at="2024-05-01",
              description="An intro to RF."),
    VideoMeta(video_id="vid2", title="No Transcript Video",
              url="https://www.youtube.com/watch?v=vid2",
              author="@sigfpe", posted_at="2024-06-01",
              description=""),
]

SEGMENTS = [(83, "Skin depth shrinks as frequency rises."),
            (95, "That is why litz wire exists.")]


def fake_lister(targets, max_videos):
    fake_lister.calls.append((list(targets), max_videos))
    return VIDS[:max_videos]


fake_lister.calls = []


def fake_fetcher(video_id):
    if video_id == "vid1":
        return SEGMENTS
    raise RuntimeError("no transcript for vid2")


def _fetch(tmp_path, **kw):
    fake_lister.calls.clear()
    kw.setdefault("max_videos", 10)
    return fetch_youtube(targets=["@sigfpe"], lister=fake_lister,
                         transcript_fetcher=fake_fetcher,
                         bronze_root=tmp_path, **kw)


def test_skips_video_without_transcript(tmp_path):
    docs = _fetch(tmp_path)
    assert len(docs) == 1
    assert docs[0].doc_id == "yt-vid1"


def test_timestamp_line_format(tmp_path):
    docs = _fetch(tmp_path)
    text = docs[0].text
    assert text.startswith("An intro to RF.")  # description prepended
    assert "[01:23] Skin depth shrinks" in text
    assert "[01:35] That is why litz wire exists." in text


def test_document_fields(tmp_path):
    docs = _fetch(tmp_path)
    d = docs[0]
    assert d.title == "RF Basics 101"
    assert d.author == "@sigfpe"
    assert d.posted_at == "2024-05-01"
    assert d.chunk_hint == "transcript"
    assert d.url == "https://www.youtube.com/watch?v=vid1"
    assert d.source == "yt-sigfpe"
    assert "An intro to RF." in d.text.splitlines()[0]


def test_max_videos_truncates(tmp_path):
    _fetch(tmp_path, max_videos=1)
    assert fake_lister.calls[-1][1] == 1


def test_bronze_written(tmp_path):
    _fetch(tmp_path)
    files = list((tmp_path / "bronze" / "yt-transcripts").glob("*.raw"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["video"]["video_id"] == "vid1"
    assert payload["segments"][0][1].startswith("Skin depth")


def test_requires_targets():
    with pytest.raises(ValueError):
        fetch_youtube()

def test_source_override_unifies_slug(tmp_path):
    # CLI computes the store slug (yt-<handle>) while the fetcher derives
    # source from the lister-resolved author — they can diverge (e.g.
    # "@BHamilton" vs "B H. Technology"). CLI must be able to pass the
    # slug in so Document.source matches the store directory.
    docs = _fetch(tmp_path, source="yt-bhamilton")
    assert docs[0].source == "yt-bhamilton"


def test_list_targets_sleeps_between_metadata_calls(monkeypatch):
    # per-video metadata re-extraction hammers yt-dlp; a delay between
    # calls keeps the channel scrape polite
    import sys
    import types

    import ragpipeline.fetchers.youtube as yt

    slept = []
    monkeypatch.setattr(yt.time, "sleep", slept.append)

    class FakeYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            if url.endswith("/videos"):
                return {"channel": "Chan",
                        "entries": [{"id": "v1"}, {"id": "v2"}]}
            return {"id": url, "title": f"V{url}", "channel": "Chan"}

    monkeypatch.setitem(sys.modules, "yt_dlp",
                        types.SimpleNamespace(YoutubeDL=FakeYDL))
    metas = yt.list_targets(["@chan"], 2)
    assert [m.video_id for m in metas] == ["v1", "v2"]
    assert len(slept) >= 1


def test_list_targets_caps_per_target(monkeypatch):
    # a two-handle manifest with max_videos=3 must get 3 from EACH
    # handle; a global cap would let the first handle consume all of it
    # and starve the second (this is what killed @BHamilton in the
    # first collect run)
    import sys
    import types

    import ragpipeline.fetchers.youtube as yt

    monkeypatch.setattr(yt.time, "sleep", lambda s: None)

    class FakeYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            if url.endswith("/videos"):
                chan = url.rstrip("/").split("/")[-2]
                return {"channel": chan,
                        "entries": [{"id": f"{chan}-v{n}"}
                                    for n in range(25)]}
            return {"id": url, "title": f"V{url}", "channel": "Chan"}

    monkeypatch.setitem(sys.modules, "yt_dlp",
                        types.SimpleNamespace(YoutubeDL=FakeYDL))
    metas = yt.list_targets(["@chanA", "@chanB"], 3)
    assert [m.video_id for m in metas] == [
        "@chanA-v0", "@chanA-v1", "@chanA-v2",
        "@chanB-v0", "@chanB-v1", "@chanB-v2"]
