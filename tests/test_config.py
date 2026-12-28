import pytest

from ragpipeline.config import Config, ConfigError, load_config


def _write(tmp_path, text):
    p = tmp_path / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_load_config_ok(tmp_path):
    p = _write(tmp_path, """
llm_url: http://127.0.0.1:9931/v1
llm_model: some-model.gguf
embed_model: BAAI/bge-m3
data_dir: ./data
""")
    cfg = load_config(p)
    assert isinstance(cfg, Config)
    assert cfg.llm_url == "http://127.0.0.1:9931/v1"
    assert cfg.llm_model == "some-model.gguf"
    assert cfg.embed_model == "BAAI/bge-m3"
    assert str(cfg.data_dir).endswith("data")


def test_search_hybrid_default_true(tmp_path):
    p = _write(tmp_path, """
llm_url: http://127.0.0.1:9931/v1
llm_model: some-model.gguf
embed_model: BAAI/bge-m3
data_dir: ./data
""")
    # measured MRR win on every seeded store → hybrid ships as the default
    assert load_config(p).search_hybrid is True


def test_search_hybrid_key_read(tmp_path):
    p = _write(tmp_path, """
llm_url: http://127.0.0.1:9931/v1
llm_model: some-model.gguf
embed_model: BAAI/bge-m3
data_dir: ./data
search_hybrid: false
""")
    # explicit opt-out still works in both directions
    assert load_config(p).search_hybrid is False


def test_load_config_missing_key_raises(tmp_path):
    p = _write(tmp_path, """
llm_url: http://127.0.0.1:9931/v1
embed_model: BAAI/bge-m3
""")
    with pytest.raises(ConfigError):
        load_config(p)

def test_quality_defaults(tmp_path):
    p = _write(tmp_path, """
llm_url: http://127.0.0.1:9931/v1
llm_model: some-model.gguf
embed_model: BAAI/bge-m3
data_dir: ./data
""")
    cfg = load_config(p)
    assert cfg.min_chars == 200
    assert cfg.languages == ["en"]
    assert cfg.dedup_near_threshold == 0.97
    assert cfg.se_api_key == ""


def test_quality_keys_read(tmp_path):
    p = _write(tmp_path, """
llm_url: http://127.0.0.1:9931/v1
llm_model: some-model.gguf
embed_model: BAAI/bge-m3
data_dir: ./data
min_chars: 50
languages: [en, de]
dedup_near_threshold: 0.9
se_api_key: abc123
""")
    cfg = load_config(p)
    assert cfg.min_chars == 50
    assert cfg.languages == ["en", "de"]
    assert cfg.dedup_near_threshold == 0.9
    assert cfg.se_api_key == "abc123"


def test_embed_defaults(tmp_path):
    p = _write(tmp_path, """
llm_url: http://127.0.0.1:9931/v1
llm_model: some-model.gguf
embed_model: BAAI/bge-m3
data_dir: ./data
""")
    cfg = load_config(p)
    assert cfg.embed_url == ""
    assert cfg.embed_dim == 1024


def test_embed_keys_read(tmp_path):
    p = _write(tmp_path, """
llm_url: http://127.0.0.1:9931/v1
llm_model: some-model.gguf
embed_model: nomic-embed-text
data_dir: ./data
embed_url: http://127.0.0.1:11434/v1
embed_dim: 768
""")
    cfg = load_config(p)
    assert cfg.embed_url == "http://127.0.0.1:11434/v1"
    assert cfg.embed_dim == 768


def test_rerank_model_default_and_key(tmp_path):
    p = _write(tmp_path, """
llm_url: http://127.0.0.1:9931/v1
llm_model: some-model.gguf
embed_model: BAAI/bge-m3
data_dir: ./data
""")
    assert load_config(p).rerank_model == ""
    p2 = _write(tmp_path, """
llm_url: http://127.0.0.1:9931/v1
llm_model: some-model.gguf
embed_model: BAAI/bge-m3
data_dir: ./data
rerank_model: BAAI/bge-reranker-base
""")
    assert load_config(p2).rerank_model == "BAAI/bge-reranker-base"


def test_whisper_model_defaults_and_overrides(tmp_path):
    cfg = load_config(_write(tmp_path, """
llm_url: http://127.0.0.1:9931/v1
llm_model: some-model.gguf
embed_model: BAAI/bge-m3
data_dir: ./data
"""))
    assert cfg.whisper_model == "large-v3"
    cfg = load_config(_write(tmp_path, """
llm_url: http://127.0.0.1:9931/v1
llm_model: some-model.gguf
embed_model: BAAI/bge-m3
data_dir: ./data
whisper_model: medium
"""))
    assert cfg.whisper_model == "medium"
