"""Process-wide loguru configuration. Call `configure_logging()` once at startup."""

from __future__ import annotations

import sys

from loguru import logger


def configure_logging(level: str = "INFO") -> None:
    """Reset loguru's default sink and install a single structured stderr sink.

    Args:
        level: Minimum log level to emit (e.g. "INFO", "DEBUG").
    """
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>"
        ),
        serialize=False,
        backtrace=False,
        diagnose=False,
    )
