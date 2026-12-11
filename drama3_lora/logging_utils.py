"""Shared logging utilities for Drama-3 LoRA.

- Emits INFO, WARNING, and ERROR logs to stderr (preserving clean JSON on stdout).
- Appends WARNING and ERROR logs (including tracebacks) to `<project_root>/error.log`.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
ERROR_LOG_FILENAME = "error.log"


def resolve_error_log_path(project_root: str | Path | None = None) -> Path:
    root = Path(project_root).resolve() if project_root else DEFAULT_PROJECT_ROOT
    return root / ERROR_LOG_FILENAME


def setup_logging(
    name: str = "drama3_lora",
    *,
    project_root: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Return a configured logger that logs INFO+ to stderr and WARNING+ to `<project_root>/error.log`."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    err_log_path = resolve_error_log_path(project_root)
    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Avoid duplicating handlers if setup_logging is called multiple times
    has_stderr = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    )
    if not has_stderr:
        sh = logging.StreamHandler(sys.stderr)
        sh.setLevel(level)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

    target_resolved = str(err_log_path.resolve())
    has_file = any(
        isinstance(h, logging.FileHandler)
        and str(Path(h.baseFilename).resolve()) == target_resolved
        for h in logger.handlers
    )
    if not has_file:
        try:
            err_log_path.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(err_log_path, mode="a", encoding="utf-8")
            fh.setLevel(logging.WARNING)
            fh.setFormatter(fmt)
            logger.addHandler(fh)
        except OSError:
            # Never crash if the log directory is read-only
            pass

    return logger
