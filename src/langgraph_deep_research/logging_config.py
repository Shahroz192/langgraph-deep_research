"""Centralized logging configuration for the application."""

import logging


def configure_logging(level: int = logging.INFO):
    """Configure logging for the application.

    Args:
        level: Logging level (default: INFO)
    """
    logging.basicConfig(level=level)

    for lib in ("httpx", "primp", "urllib3", "requests"):
        logging.getLogger(lib).setLevel(logging.WARNING)


configure_logging()
