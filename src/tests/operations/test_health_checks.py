"""Tests for health check operations."""

from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.operations.health_checks import HealthChecker, HealthStatus


@pytest.fixture
def config_health_checks_enabled() -> AppConfig:
    """Config with health checks enabled."""
    cfg = AppConfig()
    cfg.enable_health_checks = True
    cfg.embedding_provider = "voyage"
    cfg.voyage_api_key = "test_key"
    cfg.llm_provider = "gemini"
    cfg.gemini_api_key = "test_key"
    cfg.mongodb_uri = "mongodb+srv://test:test@cluster.mongodb.net"
    cfg.mongodb_db_name = "test_db"
    cfg.embedding_dimensions = 1024
    cfg.top_k = 10
    return cfg


@pytest.fixture
def config_health_checks_disabled() -> AppConfig:
    """Config with health checks disabled."""
    cfg = AppConfig()
    cfg.enable_health_checks = False
    return cfg


@pytest.fixture
def config_missing_credentials() -> AppConfig:
    """Config with missing API credentials."""
    cfg = AppConfig()
    cfg.enable_health_checks = True
    cfg.embedding_provider = "voyage"
    cfg.voyage_api_key = None
    cfg.llm_provider = "openai"
    cfg.openai_api_key = None
    cfg.mongodb_uri = None
    cfg.mongodb_db_name = None
    return cfg


class TestHealthChecker:
    """Test suite for HealthChecker."""

    def test_initialization(self, config_health_checks_enabled: AppConfig) -> None:
        """Test HealthChecker initialization."""
        checker = HealthChecker(config_health_checks_enabled)
        assert checker is not None

    def test_check_configuration_passes(
        self, config_health_checks_enabled: AppConfig
    ) -> None:
        """Test check_configuration passes with valid config."""
        checker = HealthChecker(config_health_checks_enabled)
        result = checker.check_configuration()

        assert result.status == HealthStatus.HEALTHY
        assert result.name == "configuration"

    def test_check_configuration_fails_missing_mongodb_uri(
        self, config_health_checks_enabled: AppConfig
    ) -> None:
        """Test check_configuration fails when MONGODB_URI is missing."""
        config_health_checks_enabled.mongodb_uri = None
        checker = HealthChecker(config_health_checks_enabled)
        result = checker.check_configuration()

        assert result.status == HealthStatus.UNHEALTHY
        assert "MONGODB_URI" in result.detail

    def test_check_configuration_fails_missing_mongodb_db_name(
        self, config_health_checks_enabled: AppConfig
    ) -> None:
        """Test check_configuration fails when MONGODB_DB_NAME is missing."""
        config_health_checks_enabled.mongodb_db_name = None
        checker = HealthChecker(config_health_checks_enabled)
        result = checker.check_configuration()

        assert result.status == HealthStatus.UNHEALTHY
        assert "MONGODB_DB_NAME" in result.detail

    def test_check_configuration_fails_invalid_embedding_dimensions(
        self, config_health_checks_enabled: AppConfig
    ) -> None:
        """Test check_configuration fails with invalid embedding_dimensions."""
        config_health_checks_enabled.embedding_dimensions = 0
        checker = HealthChecker(config_health_checks_enabled)
        result = checker.check_configuration()

        assert result.status == HealthStatus.UNHEALTHY

    def test_check_retrieval_readiness_passes(
        self, config_health_checks_enabled: AppConfig
    ) -> None:
        """Test check_retrieval_readiness passes with API key present."""
        checker = HealthChecker(config_health_checks_enabled)
        result = checker.check_retrieval_readiness()

        assert result.status == HealthStatus.HEALTHY
        assert result.name == "retrieval"

    def test_check_retrieval_readiness_fails(
        self, config_health_checks_enabled: AppConfig
    ) -> None:
        """Test check_retrieval_readiness fails with missing API key."""
        config_health_checks_enabled.voyage_api_key = None
        checker = HealthChecker(config_health_checks_enabled)
        result = checker.check_retrieval_readiness()

        assert result.status == HealthStatus.UNHEALTHY
        assert "voyage" in result.detail

    def test_check_generation_readiness_passes(
        self, config_health_checks_enabled: AppConfig
    ) -> None:
        """Test check_generation_readiness passes with API key present."""
        checker = HealthChecker(config_health_checks_enabled)
        result = checker.check_generation_readiness()

        assert result.status == HealthStatus.HEALTHY
        assert result.name == "generation"

    def test_check_generation_readiness_fails(
        self, config_health_checks_enabled: AppConfig
    ) -> None:
        """Test check_generation_readiness fails with missing API key."""
        config_health_checks_enabled.gemini_api_key = None
        checker = HealthChecker(config_health_checks_enabled)
        result = checker.check_generation_readiness()

        assert result.status == HealthStatus.UNHEALTHY
        assert "gemini" in result.detail

    def test_run_all_disabled(self, config_health_checks_disabled: AppConfig) -> None:
        """Test run_all returns nominal status when disabled."""
        checker = HealthChecker(config_health_checks_disabled)
        status = checker.run_all()

        assert status["overall"] == HealthStatus.HEALTHY.value

    def test_run_all_missing_credentials(
        self, config_missing_credentials: AppConfig
    ) -> None:
        """Test run_all returns unhealthy with missing credentials."""
        checker = HealthChecker(config_missing_credentials)
        status = checker.run_all()

        assert status["overall"] == HealthStatus.UNHEALTHY.value
        assert "retrieval" in status
        assert "generation" in status
        assert "configuration" in status

    def test_health_status_enum(self) -> None:
        """Test HealthStatus enum values."""
        assert HealthStatus.HEALTHY.value == "healthy"
        assert HealthStatus.DEGRADED.value == "degraded"
        assert HealthStatus.UNHEALTHY.value == "unhealthy"
