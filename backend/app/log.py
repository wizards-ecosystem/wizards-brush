"""Central logging setup. LOG_LEVEL (env var or .env, via Settings) controls
verbosity (default INFO).

Logger names reproduce the old `[tag]` print prefixes via the format string, so
console output stays as readable as before.
"""
from __future__ import annotations

import logging

FORMAT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"


def setup() -> None:
    from .config import settings  # late: config itself logs nothing at import

    level = settings.log_level.upper()
    logging.basicConfig(level=level, format=FORMAT, datefmt="%H:%M:%S")
    for n in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(n).setLevel(level)


def get(name: str) -> logging.Logger:
    return logging.getLogger(name)
