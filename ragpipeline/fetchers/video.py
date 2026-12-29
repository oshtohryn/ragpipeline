"""Video fetcher: local video files -> timestamped transcript Documents.

Speech-to-text runs through faster-whisper (CTranslate2 decodes the same
weights as openai-whisper, ~4x faster on CPU). The transcriber is an
injectable callable so tests need neither the wheel nor a model download;
the default builder imports faster-whisper lazily and fails with a message
naming the model when it or its weights are unavailable.
"""
from pathlib import Path

from ragpipeline.models import Document

from ._common import _now


def _fmt_ts(sec: float) -> str:
    """[m:ss] or [h:mm:ss] — the window format stages/chunk.py parses."""
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


# Whisper models are heavy (large-v3 ≈ 3 GB); a triggered run inside the
# long-lived UI server would pin one copy per call. Cache per model name.
_STT_MODELS: dict = {}


def _default_stt(model: str):
    def stt(path: Path) -> list[tuple[float, str]]:
        # the stt node lights only while whisper actually transcribes:
        # fetch (download/load) finishes before speech-to-text starts
        from ragpipeline.events import emit
        emit("stt", "running", file=path.name, model=model)
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                f"faster-whisper is not installed but is needed to "
                f"transcribe {path.name} with model {model!r}: "
                f"uv sync (or pip install faster-whisper)") from exc
        try:
            # device/compute pinned: ctranslate2 otherwise probes for CUDA
            # and dies on missing cublas DLLs on CPU-only boxes; int8 also
            # halves the RAM footprint.
            wm = _STT_MODELS.get(model)
            if wm is None:
                wm = WhisperModel(model, device="cpu",
                                  compute_type="int8")
                _STT_MODELS[model] = wm
            segments, _info = wm.transcribe(str(path))
        except Exception as exc:
            emit("stt", "failed", file=path.name, error=str(exc)[:90])
            raise RuntimeError(
                f"transcription of {path.name} failed with model "
                f"{model!r}: {exc}") from exc
        out = [(seg.start, seg.text.strip()) for seg in segments
               if seg.text.strip()]
        emit("stt", "done", file=path.name,
             chars=sum(len(t) for _, t in out))
        return out
    return stt


def fetch_video(path, source: str, model: str = "large-v3",
                stt=None) -> Document:
    """Transcribe one local video into a timestamped transcript Document.

    `stt` is an injectable callable (Path) -> [(start_seconds, text)];
    tests pass a fake, production uses the faster-whisper default. An
    empty speech track yields an empty-text Document so the quality gate
    drops it downstream instead of crashing the run.
    """
    p = Path(path)
    transcribe = stt if stt is not None else _default_stt(model)
    segments = [(s, t) for s, t in transcribe(p) if t]
    text = "\n".join(f"[{_fmt_ts(s)}] {t}" for s, t in segments)
    return Document(
        doc_id=f"vid-{p.stem}", source=source, title=p.stem,
        text=text, url=None, collected_at=_now(),
        chunk_hint="transcript",
    )
