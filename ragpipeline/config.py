"""Config loading from YAML."""
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_REQUIRED = ("llm_url", "llm_model", "embed_model", "data_dir")


class ConfigError(Exception):
    pass


@dataclass
class Config:
    llm_url: str
    llm_model: str
    embed_model: str
    data_dir: Path
    search_hybrid: bool = True
    min_chars: int = 200
    languages: list[str] = field(default_factory=lambda: ["en"])
    dedup_near_threshold: float = 0.97
    se_api_key: str = ""
    # remote embeddings: when embed_url is set, the pipeline uses an
    # OpenAI-compatible /embeddings endpoint instead of downloading a
    # sentence-transformers model. embed_dim only applies to remote
    # embedders (local Embedder declares vector_dim on the class).
    embed_url: str = ""
    embed_dim: int = 1024
    # texts per embeddings request / model.encode call — bounds peak
    # memory on large ingests (one giant payload used to OOM the box)
    embed_batch_size: int = 32
    # passages per classification prompt — batching is the cheapest
    # speed/token win on ingest (fewer round-trips to llama-server)
    classify_batch_size: int = 8
    # small-to-big retrieval: neighbours added around each search hit.
    # 0 = off; the CLI --expand flag overrides per run
    expand_context: int = 0
    # optional cross-encoder for search reranking (e.g.
    # BAAI/bge-reranker-base); empty disables reranking
    rerank_model: str = ""
    whisper_model: str = "large-v3"


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    missing = [k for k in _REQUIRED if k not in raw or raw[k] in (None, "")]
    if missing:
        raise ConfigError(f"config {path} missing keys: {', '.join(missing)}")
    return Config(
        llm_url=str(raw["llm_url"]),
        llm_model=str(raw["llm_model"]),
        embed_model=str(raw["embed_model"]),
        data_dir=Path(raw["data_dir"]),
        search_hybrid=bool(raw.get("search_hybrid", True)),
        min_chars=int(raw.get("min_chars", 200)),
        languages=list(raw.get("languages", ["en"])),
        dedup_near_threshold=float(raw.get("dedup_near_threshold", 0.97)),
        se_api_key=str(raw.get("se_api_key", "") or ""),
        embed_url=str(raw.get("embed_url", "") or ""),
        embed_dim=int(raw.get("embed_dim", 1024) or 1024),
        embed_batch_size=int(raw.get("embed_batch_size", 32) or 32),
        classify_batch_size=int(raw.get("classify_batch_size", 8) or 8),
        expand_context=int(raw.get("expand_context", 0) or 0),
        rerank_model=str(raw.get("rerank_model", "") or ""),
        whisper_model=str(raw.get("whisper_model") or "large-v3"),
    )
