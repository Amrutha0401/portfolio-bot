"""Process-wide loguru configuration. Call `configure_logging()` once at startup."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from loguru import Record

_BASE_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>"
)


def _format(record: Record) -> str:
    """Append structured `extra` fields to each line only when present."""
    suffix = " | {extra}" if record["extra"] else ""
    return f"{_BASE_FORMAT}{suffix}\n"


def configure_logging(level: str = "INFO") -> None:
    """Reset loguru's default sink and install a single structured stderr sink.

    Args:
        level: Minimum log level to emit (e.g. "INFO", "DEBUG").
    """
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        format=_format,
        serialize=False,
        backtrace=False,
        diagnose=False,
    )
