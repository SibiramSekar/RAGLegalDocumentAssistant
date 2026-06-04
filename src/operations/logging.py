"""Centralised logging service for the LDA operations layer.

Configures Python's ``logging`` framework once at startup using values from
``AppConfig`` (log_level, log_queries, log_responses, log_errors).  All
subsystems obtain named loggers via the standard library; this module only
controls the root-level format and level.

Conditional helpers (log_query, log_response, log_error) let callers emit
entries without knowing which config flag gates each category.
"""

from __future__ import annotations

import logging as _stdlib_logging

from src.core.config import AppConfig

_CONFIGURED: bool = False
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class LDALogger:
    """Configures application-wide logging and provides conditional helpers.

    Call ``LDALogger.configure(config)`` once at process startup.  After
    that, every subsystem uses ``logging.getLogger(__name__)`` in the normal
    way — this class does not replace the standard library.
    """

    @staticmethod
    def configure(config: AppConfig) -> None:
        """Set up the root logger level and format from config.

        Idempotent — safe to call multiple times; only the first call has
        effect.

        Args:
            config: Application configuration supplying ``log_level``.
        """
        global _CONFIGURED
        if _CONFIGURED:
            return

        level = getattr(_stdlib_logging, config.log_level.upper(), _stdlib_logging.INFO)
        _stdlib_logging.basicConfig(
            level=level,
            format=_LOG_FORMAT,
            datefmt=_DATE_FORMAT,
            force=True,
        )
        _CONFIGURED = True

        _stdlib_logging.getLogger(__name__).info(
            "Logging configured: level=%s log_queries=%s log_responses=%s log_errors=%s",
            config.log_level,
            config.log_queries,
            config.log_responses,
            config.log_errors,
        )

    @staticmethod
    def reset() -> None:
        """Reset the configured flag (testing only)."""
        global _CONFIGURED
        _CONFIGURED = False

    @staticmethod
    def log_query(
        logger: _stdlib_logging.Logger,
        query: str,
        config: AppConfig,
    ) -> None:
        """Emit a query log entry when ``config.log_queries`` is enabled.

        Args:
            logger: The caller's named logger.
            query: Raw user query string.
            config: Application configuration.
        """
        if config.log_queries:
            logger.info("QUERY: %r", query)

    @staticmethod
    def log_response(
        logger: _stdlib_logging.Logger,
        response: str,
        config: AppConfig,
        preview_chars: int = 300,
    ) -> None:
        """Emit a response log entry when ``config.log_responses`` is enabled.

        Args:
            logger: The caller's named logger.
            response: Full LLM response text.
            config: Application configuration.
            preview_chars: Maximum characters to emit (avoids log flooding).
        """
        if config.log_responses:
            preview = response[:preview_chars]
            logger.info("RESPONSE: %r", preview)

    @staticmethod
    def log_error(
        logger: _stdlib_logging.Logger,
        error: Exception,
        context: str,
        config: AppConfig,
    ) -> None:
        """Emit an error log entry when ``config.log_errors`` is enabled.

        Args:
            logger: The caller's named logger.
            error: The caught exception.
            context: Human-readable description of the operation that failed.
            config: Application configuration.
        """
        if config.log_errors:
            logger.error("ERROR [%s]: %s", context, error, exc_info=True)
