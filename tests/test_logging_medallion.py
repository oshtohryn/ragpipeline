import logging

from ragpipeline.logging_setup import setup_logging
from ragpipeline.medallion import bronze_path, ensure_layout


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


def test_ensure_layout_creates_medallion_tree(tmp_path):
    root = ensure_layout(tmp_path / "src-z")
    assert (root / "bronze").is_dir()
    assert (root / "silver" / "stages").is_dir()
    assert (root / "gold" / "figures").is_dir()


def test_setup_logging_rotation(tmp_path):
    # the global CLI log (max_bytes > 0) rotates instead of growing
    # without bound across invocations; per-run logs keep the plain handler
    logger = setup_logging(tmp_path / "global.log",
                           name="ragpipeline.test3", max_bytes=400)
    for i in range(50):
        logger.info("padding record %03d %s", i, "x" * 60)
    for h in logger.handlers:
        h.flush()
    assert (tmp_path / "global.log.1").exists()      # rotated at least once
    current = (tmp_path / "global.log").read_text(encoding="utf-8")
    assert len(current) < 700                        # bounded by max_bytes
    assert "padding record 049" in current           # logging continued


def test_setup_logging_switches_run_log(tmp_path):
    # collect opens a run.log per source on the shared logger; the old
    # file handler must be closed, not accumulated, or every log ends up
    # receiving every source's records
    logger = setup_logging(tmp_path / "src-a" / "run.log",
                           name="ragpipeline.test2")
    logger.info("record from a")
    setup_logging(tmp_path / "src-b" / "run.log",
                  name="ragpipeline.test2")
    logger.info("record from b")
    for h in logger.handlers:
        h.flush()
    file_handlers = [h for h in logger.handlers
                     if isinstance(h, logging.FileHandler)]
    assert len(file_handlers) == 1
    assert file_handlers[0].baseFilename == str(
        (tmp_path / "src-b" / "run.log").resolve())
    a = (tmp_path / "src-a" / "run.log").read_text(encoding="utf-8")
    b = (tmp_path / "src-b" / "run.log").read_text(encoding="utf-8")
    assert "record from a" in a
    assert "record from a" not in b
    assert "record from b" in b
