"""Logging configuration for the application."""

import logging

from app.core.config import Settings


def configure_logging(settings: Settings) -> logging.Logger:
    """Configure and return the application logger."""
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )
    return logging.getLogger(settings.app_name)
