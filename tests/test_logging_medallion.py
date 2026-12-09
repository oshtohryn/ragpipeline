import logging
from pathlib import Path

from ragpipeline.logging_setup import setup_logging
from ragpipeline.medallion import ensure_layout, bronze_path, silver_dir, gold_dir


def test_setup_logging_writes_run_log(tmp_path):
    logger = setup_logging(tmp_path / "run.log", name="ragpipeline.test1")
    logger.info("hello step")
    for h in logger.handlers:
        h.flush()
    content = (tmp_path / "run.log").read_text(encoding="utf-8")
    assert "hello step" in content
    assert "INFO" in content
    # idempotent: second call does not duplicate handlers
    setup_logging(tmp_path / "run.log", name="ragpipeline.test1")
    file_handlers = [h for h in logger.handlers
                     if isinstance(h, logging.FileHandler)]
    assert len(file_handlers) == 1


def test_ensure_layout_creates_medallion_dirs(tmp_path):
    root = ensure_layout(tmp_path / "src-x")
    assert (root / "bronze").is_dir()
    assert (root / "silver" / "stages").is_dir()
    assert (root / "gold" / "figures").is_dir()
    assert (root / "run.log").parent == root


def test_bronze_path_writes_raw_snapshot(tmp_path):
    root = ensure_layout(tmp_path / "src-y")
    p = bronze_path(root, "fetch", "https://example.com/a",
                    content="<html>raw</html>")
    assert p.exists()
    assert "<html>raw</html>" in p.read_text(encoding="utf-8")
    assert "example-com" in p.name or "a" in p.name


def test_silver_gold_helpers(tmp_path):
    root = ensure_layout(tmp_path / "src-z")
    assert silver_dir(root).name == "silver"
    assert gold_dir(root).name == "gold"
    assert (gold_dir(root) / "figures").is_dir()
