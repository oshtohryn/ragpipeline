import pytest

from ragpipeline.guardrails import (
    GuardrailError,
    validate_config,
    validate_document,
    validate_url,
)


def test_validate_url_accepts_http():
    assert validate_url("https://example.com/x") == "https://example.com/x"


def test_validate_url_rejects_bad_scheme():
    with pytest.raises(GuardrailError):
        validate_url("ftp://example.com/x")
    with pytest.raises(GuardrailError):
        validate_url("file:///etc/passwd")


def test_validate_url_rejects_empty_and_garbage():
    with pytest.raises(GuardrailError):
        validate_url("")
    with pytest.raises(GuardrailError):
        validate_url("not a url")


def test_validate_document_rejects_empty_text():
    from ragpipeline.models import Document
    doc = Document(doc_id="d", source="s", title="t", text="   ")
    with pytest.raises(GuardrailError):
        validate_document(doc)


def test_validate_document_rejects_missing_source():
    from ragpipeline.models import Document
    doc = Document(doc_id="d", source="", title="t", text="some content")
    with pytest.raises(GuardrailError):
        validate_document(doc)


def test_validate_document_accepts_good():
    from ragpipeline.models import Document
    doc = Document(doc_id="d", source="s", title="t",
                   text="real content that is long enough to pass the "
                        "guardrail minimum length check")
    validate_document(doc)  # no raise


def test_validate_config_rejects_bad_llm_url():
    from pathlib import Path

    from ragpipeline.config import Config
    cfg = Config(llm_url="herp-derp", llm_model="m",
                 embed_model="e", data_dir=Path("."))
    with pytest.raises(GuardrailError):
        validate_config(cfg)


def test_validate_config_accepts_good():
    from pathlib import Path

    from ragpipeline.config import Config
    cfg = Config(llm_url="http://127.0.0.1:9931/v1", llm_model="m",
                 embed_model="e", data_dir=Path("."))
    validate_config(cfg)  # no raise
