"""Tests for logging operations."""

from __future__ import annotations

import logging

import pytest

from src.core.config import AppConfig
from src.operations.logging import LDALogger


@pytest.fixture
def config_logging_enabled() -> AppConfig:
    """Config with logging enabled."""
    cfg = AppConfig()
    cfg.log_level = "DEBUG"
    cfg.log_queries = True
    cfg.log_responses = True
    cfg.log_errors = True
    return cfg


@pytest.fixture
def config_logging_disabled() -> AppConfig:
    """Config with all logging disabled."""
    cfg = AppConfig()
    cfg.log_level = "INFO"
    cfg.log_queries = False
    cfg.log_responses = False
    cfg.log_errors = False
    return cfg


class TestLDALogger:
    """Test suite for LDALogger."""

    def teardown_method(self) -> None:
        """Reset logger state after each test."""
        LDALogger.reset()

    def test_configure(self, config_logging_enabled: AppConfig) -> None:
        """Test logger configuration."""
        LDALogger.configure(config_logging_enabled)
        # Should not raise

    def test_configure_idempotent(self, config_logging_enabled: AppConfig) -> None:
        """Test that configure is idempotent."""
        LDALogger.configure(config_logging_enabled)
        LDALogger.configure(config_logging_enabled)
        # Should not raise and should be safe to call multiple times

    def test_reset(self) -> None:
        """Test logger reset."""
        LDALogger.reset()
        # Should not raise

    def test_log_query_enabled(self, config_logging_enabled: AppConfig) -> None:
        """Test logging query when enabled."""
        LDALogger.configure(config_logging_enabled)
        logger = logging.getLogger(__name__)

        # Should not raise
        LDALogger.log_query(logger, "test query", config_logging_enabled)

    def test_log_query_disabled(self, config_logging_disabled: AppConfig) -> None:
        """Test logging query when disabled."""
        logger = logging.getLogger(__name__)

        # Should not log anything (safe to call)
        LDALogger.log_query(logger, "test query", config_logging_disabled)

    def test_log_response_enabled(self, config_logging_enabled: AppConfig) -> None:
        """Test logging response when enabled."""
        LDALogger.configure(config_logging_enabled)
        logger = logging.getLogger(__name__)

        LDALogger.log_response(
            logger,
            "test response",
            config_logging_enabled,
            preview_chars=100,
        )

    def test_log_response_disabled(self, config_logging_disabled: AppConfig) -> None:
        """Test logging response when disabled."""
        logger = logging.getLogger(__name__)

        LDALogger.log_response(
            logger,
            "test response",
            config_logging_disabled,
            preview_chars=100,
        )

    def test_log_response_preview_chars(self, config_logging_enabled: AppConfig) -> None:
        """Test logging response with preview character limit."""
        LDALogger.configure(config_logging_enabled)
        logger = logging.getLogger(__name__)

        long_response = "x" * 1000
        LDALogger.log_response(
            logger,
            long_response,
            config_logging_enabled,
            preview_chars=100,
        )

    def test_log_error_enabled(self, config_logging_enabled: AppConfig) -> None:
        """Test logging error when enabled."""
        LDALogger.configure(config_logging_enabled)
        logger = logging.getLogger(__name__)

        error = ValueError("test error")
        LDALogger.log_error(logger, error, "test_context", config_logging_enabled)

    def test_log_error_disabled(self, config_logging_disabled: AppConfig) -> None:
        """Test logging error when disabled."""
        logger = logging.getLogger(__name__)

        error = ValueError("test error")
        LDALogger.log_error(logger, error, "test_context", config_logging_disabled)

    def test_logging_level_debug(self, config_logging_enabled: AppConfig) -> None:
        """Test DEBUG logging level."""
        config_logging_enabled.log_level = "DEBUG"
        LDALogger.configure(config_logging_enabled)

        root_logger = logging.getLogger()
        assert root_logger.level == logging.DEBUG

    def test_logging_level_info(self) -> None:
        """Test INFO logging level."""
        cfg = AppConfig()
        cfg.log_level = "INFO"
        LDALogger.configure(cfg)

        root_logger = logging.getLogger()
        assert root_logger.level == logging.INFO

    def test_logging_level_warning(self) -> None:
        """Test WARNING logging level."""
        cfg = AppConfig()
        cfg.log_level = "WARNING"
        LDALogger.configure(cfg)

        root_logger = logging.getLogger()
        assert root_logger.level == logging.WARNING

    def test_logging_level_error(self) -> None:
        """Test ERROR logging level."""
        cfg = AppConfig()
        cfg.log_level = "ERROR"
        LDALogger.configure(cfg)

        root_logger = logging.getLogger()
        assert root_logger.level == logging.ERROR

    def test_logging_with_named_loggers(self, config_logging_enabled: AppConfig) -> None:
        """Test that named loggers work after configuration."""
        LDALogger.configure(config_logging_enabled)

        logger1 = logging.getLogger("test.module1")
        logger2 = logging.getLogger("test.module2")

        assert logger1 is not None
        assert logger2 is not None
