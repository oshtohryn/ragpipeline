"""Config loading from YAML."""
from dataclasses import dataclass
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
    search_hybrid: bool = False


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
        search_hybrid=bool(raw.get("search_hybrid", False)),
    )