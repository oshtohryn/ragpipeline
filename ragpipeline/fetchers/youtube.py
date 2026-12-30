"""YouTube fetcher: video metadata via yt-dlp, transcripts via
youtube-transcript-api (no API key). Audio/Whisper is out of scope.

`lister` and `transcript_fetcher` are injectables so tests never import
yt-dlp; the defaults are thin wrappers with the same signatures.
"""
import json
import logging
import time
from pathlib import Path

from ragpipeline.events import emit
from ragpipeline.fetchers._common import _now
from ragpipeline.models import Document, VideoMeta
from ragpipeline.utils import slugify

log = logging.getLogger(__name__)


def list_targets(targets: list[str], max_videos: int,
                 delay: float = 1.0) -> list[VideoMeta]:
    """Default lister: resolve channel handles/URLs and video URLs with
    yt-dlp (flat extraction for channels, full metadata per video).

    max_videos is a PER-TARGET cap: a channel handle contributes at
    most max_videos videos, so a two-handle manifest does not starve
    the second handle when the first one has years of uploads.
    """
    import yt_dlp

    out: list[VideoMeta] = []
    per_video_calls = 0
    for target in targets:
        got = 0
        url = target
        if url.startswith("@"):
            url = f"https://www.youtube.com/{url}/videos"
        opts = {"quiet": True, "no_warnings": True, "extract_flat": True,
                "skip_download": True, "socket_timeout": 15}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        entries = info.get("entries") or [info]
        channel = info.get("channel") or ""
        for entry in entries:
            if got >= max_videos:
                break
            if not entry.get("id"):
                continue
            if channel:
                # re-extract per-video metadata (flat rows lack fields);
                # delay between calls keeps the channel scrape polite
                if per_video_calls:
                    time.sleep(delay)
                per_video_calls += 1
                with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True,
                                       "skip_download": True,
                                       "socket_timeout": 15}) as ydl2:
                    entry = ydl2.extract_info(entry["id"], download=False)
            out.append(_to_meta(entry, channel))
            got += 1
    return out


def _to_meta(entry: dict, channel: str = "") -> VideoMeta:
    upload = str(entry.get("upload_date") or "")
    posted = (f"{upload[:4]}-{upload[4:6]}-{upload[6:8]}"
              if len(upload) == 8 else "")
    return VideoMeta(
        video_id=entry.get("id", ""),
        title=entry.get("title", ""),
        url=f"https://www.youtube.com/watch?v={entry.get('id', '')}",
        author=entry.get("channel") or channel or "",
        posted_at=posted,
        description=entry.get("description", "") or "")


def fetch_transcript(video_id: str) -> list[tuple[int, str]]:
    """Default transcript fetcher: (start_seconds, text) segments,
    preferring English. Raises RuntimeError when no transcript exists."""
    from youtube_transcript_api import YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    try:
        listing = api.list(video_id)
        transcript = None
        try:
            transcript = listing.find_manually_created_transcript(["en"])
        except Exception:
            try:
                transcript = listing.find_generated_transcript(["en"])
            except Exception:
                for t in listing:
                    transcript = t
                    break
        if transcript is None:
            raise RuntimeError(f"no transcript for {video_id}")
        fetched = transcript.fetch()
        snippets = getattr(fetched, "snippets", fetched)
        return [(int(sn.start), sn.text) for sn in snippets]
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"no transcript for {video_id}: {exc}") from exc


def download_audio(url: str, out_wav: str) -> None:
    """Default audio fetcher: yt-dlp bestaudio + ffmpeg to 16 kHz mono wav."""
    import subprocess
    import tempfile

    import yt_dlp

    with tempfile.TemporaryDirectory() as tmp:
        opts = {"quiet": True, "no_warnings": True,
                "format": "bestaudio/best",
                "socket_timeout": 15,
                "outtmpl": str(Path(tmp) / "audio.%(ext)s")}
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
        src = next(Path(tmp).glob("audio.*"))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                        "-ar", "16000", "-ac", "1", out_wav], check=True)


def stt_segments(url: str, model: str = "large-v3") -> list[tuple[int, str]]:
    """Whisper over downloaded audio: (start_seconds, text) segments."""
    import tempfile

    from ragpipeline.fetchers.video import _default_stt

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
        wav = fh.name
    try:
        download_audio(url, wav)
        # audio is on disk: fetch is done — only now does whisper start,
        # so the DAG never shows fetch and stt running at once
        emit("fetch", "done", url=url)
        # _default_stt returns a path-taking closure (memoized model inside)
        segs = _default_stt(model)(Path(wav))
        return [(int(s), t) for s, t in segs if t]
    finally:
        Path(wav).unlink(missing_ok=True)


def _fmt_ts(seconds: int) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def fetch_youtube(targets: list[str] | None = None,
                  channel: str | None = None,
                  max_videos: int = 10,
                  lister=None, transcript_fetcher=None, source: str = "",
                  bronze_root=None, delay: float = 1.0,
                  stt_model: str | None = None,
                  stt=None) -> list[Document]:
    """Merge targets + channel, resolve metadata, fetch transcripts.

    With `stt_model` set, audio is downloaded and transcribed with
    faster-whisper instead of reading captions — use when captions are
    missing or wrong (or the language you need has no track).
    Videos without transcripts are skipped with a warning. Returns
    Documents with chunk_hint="transcript".
    """
    all_targets = list(targets or [])
    if channel:
        all_targets.append(channel)
    if not all_targets:
        raise ValueError("youtube fetch needs targets and/or channel")
    lister = lister or list_targets
    transcript_fetcher = transcript_fetcher or fetch_transcript
    segmenter = stt or (stt_segments if stt_model else None)

    metas = lister(all_targets, max_videos)
    if not metas:
        return []

    first = metas[0]
    handle = (first.author or "").lstrip("@")
    # CLI passes the store slug so Document.source never diverges from
    # the directory the store lives in (author != handle is common)
    source = source or f"yt-{slugify(handle or first.video_id)}"
    collected_at = _now()

    docs: list[Document] = []
    for i, meta in enumerate(metas):
        try:
            if segmenter:
                segments = segmenter(meta.url, stt_model)
            else:
                segments = transcript_fetcher(meta.video_id)
                emit("fetch", "done", video=meta.video_id)
        except RuntimeError as exc:
            log.warning("[youtube] skipping %s: %s", meta.video_id, exc)
            continue
        if not segments:
            log.warning("[youtube] skipping %s: empty transcript",
                        meta.video_id)
            continue
        lines = [f"[{_fmt_ts(start)}] {text}" for start, text in segments]
        text = "\n".join(lines)
        if meta.description:
            desc = meta.description[:500]
            text = f"{desc}\n\n{text}"
        if bronze_root is not None:
            from ragpipeline.medallion import bronze_path
            bronze_path(bronze_root, "yt-transcripts", meta.video_id,
                        json.dumps({"video": meta.__dict__,
                                    "segments": segments},
                                   ensure_ascii=False))
        docs.append(Document(
            doc_id=f"yt-{meta.video_id}", source=source, title=meta.title,
            text=text, url=meta.url, collected_at=collected_at,
            author=meta.author, posted_at=meta.posted_at,
            tags=[], thread_id="", parent_id="", language="",
            chunk_hint="transcript"))
        if i < len(metas) - 1:
            time.sleep(delay)
    return docs
