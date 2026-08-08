"""Logging setup for the Commodity RAG application."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from commodity_rag.config import AppSettings, settings


def configure_logging(config: AppSettings = settings) -> logging.Logger:
    """Configure and return the package logger."""
    config.paths.logs_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("commodity_rag")
    logger.setLevel(config.logging.level)
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(module)s:%(lineno)d | %(message)s"
    )

    if not any(isinstance(handler, logging.StreamHandler) for handler in logger.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if config.logging.log_to_file and not any(isinstance(handler, RotatingFileHandler) for handler in logger.handlers):
        file_handler = RotatingFileHandler(
            config.paths.logs_dir / config.logging.filename,
            maxBytes=5_000_000,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


logger = configure_logging()

