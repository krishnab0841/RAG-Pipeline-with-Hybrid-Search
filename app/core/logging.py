"""
Structured logging configuration.

Provides a consistent logger factory used throughout the application.
Sensitive data (API keys, secrets, document content) must never be logged.
"""

import logging
import sys
from app.core.config import settings


def get_logger(name: str) -> logging.Logger:
    """Create a configured logger with structured formatting."""
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
        logger.propagate = False

    return logger
