"""Input validation guardrails: fail fast with clear messages, not deep crashes."""
from urllib.parse import urlparse

from ragpipeline.models import Document


class GuardrailError(Exception):
    """Raised when input fails validation before any work is done."""


def validate_url(url: str) -> str:
    """Accept only absolute http(s) URLs; reject everything else."""
    if not url or not isinstance(url, str):
        raise GuardrailError("url is empty")
    p = urlparse(url.strip())
    if p.scheme not in ("http", "https"):
        raise GuardrailError(
            f"unsupported url scheme {p.scheme!r} (need http/https): {url}")
    if not p.netloc or "." not in p.netloc:
        raise GuardrailError(f"invalid url host: {url}")
    return url.strip()


def validate_document(doc: Document) -> None:
    """A Document must have a source and non-trivial text to be ingested."""
    if not doc.source or not doc.source.strip():
        raise GuardrailError(f"document {doc.doc_id!r} has no source")
    if len(doc.text.strip()) < 40:
        raise GuardrailError(
            f"document {doc.doc_id!r} has too little text "
            f"({len(doc.text.strip())} chars, need >= 40)")


def validate_config(cfg) -> None:
    """Config must point at a plausible OpenAI-compatible endpoint."""
    url = getattr(cfg, "llm_url", "") or ""
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.netloc:
        raise GuardrailError(
            f"config llm_url is not a valid http(s) URL: {url!r}")
    if not getattr(cfg, "llm_model", ""):
        raise GuardrailError("config llm_model is empty")
    if not getattr(cfg, "embed_model", ""):
        raise GuardrailError("config embed_model is empty")
