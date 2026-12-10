"""Logging best practices: one configured logger per run.

- file handler to <source>/run.log (survives the run, greppable)
- console handler with step-visible format
- idempotent: repeated setup does not duplicate handlers
"""
import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(log_path: Path, name: str = "ragpipeline",
                  level: int = logging.INFO) -> logging.Logger:
    """Configure (or reuse) the pipeline logger; returns it."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # file handler: exactly one at a time. A collect run opens a run.log
    # per source on the same logger; without removing the previous one,
    # handlers pile up and every log receives every source's records.
    target = str(log_path.resolve())
    have_file = False
    for h in list(logger.handlers):
        if isinstance(h, logging.FileHandler):
            if getattr(h, "baseFilename", None) == target:
                have_file = True
            else:
                logger.removeHandler(h)
                h.close()
    if not have_file:
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(logging.Formatter(_FORMAT))
        logger.addHandler(fh)

    # console handler: attach once
    have_console = any(isinstance(h, logging.StreamHandler)
                       and not isinstance(h, logging.FileHandler)
                       for h in logger.handlers)
    if not have_console:
        ch = logging.StreamHandler(sys.stderr)
        ch.setFormatter(logging.Formatter(_FORMAT))
        logger.addHandler(ch)

    return logger


def get_logger(name: str = "ragpipeline") -> logging.Logger:
    return logging.getLogger(name)
