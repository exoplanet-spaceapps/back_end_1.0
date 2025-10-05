"""Logging configuration and utilities for the exoplanet prediction backend."""

from __future__ import annotations
import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler
from typing import Optional
from .config import get_config


def setup_logger(
    name: str = "exoplanet_backend",
    config: Optional[LoggingConfig] = None
) -> logging.Logger:
    """
    Set up a logger with both file and console handlers.

    Args:
        name: Logger name
        config: Logging configuration object

    Returns:
        Configured logger instance
    """
    if config is None:
        config = get_config().logging

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, config.level.upper()))

    # Remove existing handlers
    logger.handlers = []

    # Create formatter
    formatter = logging.Formatter(config.format)

    # Add console handler if enabled
    if config.enable_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        console_handler.setLevel(getattr(logging, config.level.upper()))
        logger.addHandler(console_handler)

    # Add file handler if enabled
    if config.enable_file and config.file_path:
        # Create log directory if it doesn't exist
        log_dir = Path(config.file_path).parent
        log_dir.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            config.file_path,
            maxBytes=config.max_bytes,
            backupCount=config.backup_count
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(getattr(logging, config.level.upper()))
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "exoplanet_backend") -> logging.Logger:
    """
    Get a logger instance.

    Args:
        name: Logger name

    Returns:
        Logger instance
    """
    return logging.getLogger(name)


# Request logging utilities
def log_request_info(logger: logging.Logger, request) -> None:
    """
    Log information about an incoming request.

    Args:
        logger: Logger instance
        request: Flask request object
    """
    logger.info(
        f"Request: {request.method} {request.path} - "
        f"From: {request.remote_addr} - "
        f"Files: {list(request.files.keys()) if request.files else 'None'} - "
        f"Form: {list(request.form.keys()) if request.form else 'None'}"
    )


def log_response_info(logger: logging.Logger, response, duration: float) -> None:
    """
    Log information about an outgoing response.

    Args:
        logger: Logger instance
        response: Flask response object
        duration: Request processing duration in seconds
    """
    logger.info(
        f"Response: {response.status_code} - "
        f"Duration: {duration:.3f}s - "
        f"Size: {len(response.get_data())} bytes"
    )


def log_error(logger: logging.Logger, error: Exception, context: str = "") -> None:
    """
    Log an error with context.

    Args:
        logger: Logger instance
        error: Exception that occurred
        context: Additional context about where the error occurred
    """
    logger.error(
        f"Error in {context}: {error.__class__.__name__}: {str(error)}",
        exc_info=True
    )