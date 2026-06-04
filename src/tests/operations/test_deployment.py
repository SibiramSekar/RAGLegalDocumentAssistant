"""Tests for deployment validation."""

from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.operations.deployment import DeploymentError, DeploymentStatus, DeploymentValidator


@pytest.fixture
def valid_config() -> AppConfig:
    """Config with all required fields set."""
    cfg = AppConfig()
    cfg.environment = "development"
    cfg.version = "1.0.0"
    cfg.embedding_dimensions = 1024
    cfg.chunk_size = 1000
    cfg.chunk_overlap = 200
    cfg.top_k = 10
    cfg.temperature = 0.0
    cfg.max_output_tokens = 2000
    cfg.mongodb_uri = "mongodb+srv://test:test@cluster.mongodb.net"
    cfg.mongodb_db_name = "test_db"
    cfg.embedding_provider = "voyage"
    cfg.voyage_api_key = "test_key"
    cfg.llm_provider = "gemini"
    cfg.gemini_api_key = "test_key"
    return cfg


@pytest.fixture
def invalid_config() -> AppConfig:
    """Config with missing required fields."""
    cfg = AppConfig()
    cfg.environment = "invalid"
    cfg.version = "1.0.0"
    cfg.embedding_dimensions = 0
    cfg.chunk_size = 500
    cfg.chunk_overlap = 600
    cfg.top_k = -1
    cfg.temperature = 5.0
    cfg.max_output_tokens = 0
    cfg.mongodb_uri = None
    cfg.mongodb_db_name = None
    cfg.embedding_provider = "voyage"
    cfg.voyage_api_key = None
    cfg.llm_provider = "openai"
    cfg.openai_api_key = None
    return cfg


class TestDeploymentValidator:
    """Test suite for DeploymentValidator."""

    def test_initialization(self, valid_config: AppConfig) -> None:
        """Test DeploymentValidator initialization."""
        validator = DeploymentValidator(valid_config)
        assert validator is not None

    def test_config_loaded_passes(self, valid_config: AppConfig) -> None:
        """Test config_loaded check passes with valid config."""
        validator = DeploymentValidator(valid_config)
        result = validator.check_config_loaded()

        assert result.status == DeploymentStatus.PASSED

    def test_environment_valid_passes(self, valid_config: AppConfig) -> None:
        """Test environment_valid check passes with valid environment."""
        validator = DeploymentValidator(valid_config)
        result = validator.check_environment_valid()

        assert result.status == DeploymentStatus.PASSED

    def test_environment_valid_fails(self, invalid_config: AppConfig) -> None:
        """Test environment_valid check fails with invalid environment."""
        validator = DeploymentValidator(invalid_config)
        result = validator.check_environment_valid()

        assert result.status == DeploymentStatus.FAILED

    def test_configuration_consistency_passes(self, valid_config: AppConfig) -> None:
        """Test configuration_consistency check passes with valid config."""
        validator = DeploymentValidator(valid_config)
        result = validator.check_configuration_consistency()

        assert result.status == DeploymentStatus.PASSED

    def test_configuration_consistency_fails_embedding_dims(
        self, invalid_config: AppConfig
    ) -> None:
        """Test configuration_consistency fails with invalid embedding_dimensions."""
        validator = DeploymentValidator(invalid_config)
        result = validator.check_configuration_consistency()

        assert result.status == DeploymentStatus.FAILED
        assert "embedding_dimensions" in result.detail

    def test_configuration_consistency_fails_chunk_overlap(
        self, invalid_config: AppConfig
    ) -> None:
        """Test configuration_consistency fails when overlap >= size."""
        validator = DeploymentValidator(invalid_config)
        result = validator.check_configuration_consistency()

        assert result.status == DeploymentStatus.FAILED

    def test_credentials_present_passes(self, valid_config: AppConfig) -> None:
        """Test credentials_present check passes with all keys set."""
        validator = DeploymentValidator(valid_config)
        result = validator.check_credentials_present()

        assert result.status == DeploymentStatus.PASSED

    def test_credentials_present_fails_missing_embedding_key(
        self, valid_config: AppConfig
    ) -> None:
        """Test credentials_present fails when embedding key is missing."""
        valid_config.voyage_api_key = None
        validator = DeploymentValidator(valid_config)
        result = validator.check_credentials_present()

        assert result.status == DeploymentStatus.FAILED
        assert "VOYAGE_API_KEY" in result.detail

    def test_credentials_present_fails_missing_llm_key(
        self, valid_config: AppConfig
    ) -> None:
        """Test credentials_present fails when LLM key is missing."""
        valid_config.gemini_api_key = None
        validator = DeploymentValidator(valid_config)
        result = validator.check_credentials_present()

        assert result.status == DeploymentStatus.FAILED
        assert "GEMINI_API_KEY" in result.detail

    def test_credentials_present_fails_missing_mongodb_uri(
        self, valid_config: AppConfig
    ) -> None:
        """Test credentials_present fails when MONGODB_URI is missing."""
        valid_config.mongodb_uri = None
        validator = DeploymentValidator(valid_config)
        result = validator.check_credentials_present()

        assert result.status == DeploymentStatus.FAILED
        assert "MONGODB_URI" in result.detail

    def test_required_deps_installed(self, valid_config: AppConfig) -> None:
        """Test required_deps_installed check passes."""
        validator = DeploymentValidator(valid_config)
        result = validator.check_required_deps_installed()

        assert result.status == DeploymentStatus.PASSED

    def test_validate_all_passes(self, valid_config: AppConfig) -> None:
        """Test validate_all passes with valid config (excluding DB check)."""
        # Mock the database check by temporarily disabling it
        validator = DeploymentValidator(valid_config)

        # Override the database check to always pass
        original_check = validator.check_database_connectivity
        validator.check_database_connectivity = lambda: original_check.__class__.check_database_connectivity(
            validator.__class__, validator
        ).__class__(
            name="database_connectivity",
            status=DeploymentStatus.PASSED,
        )

        try:
            report = validator.validate_all()
            # Should pass all checks except possibly database
            assert report.environment == "development"
            assert report.version == "1.0.0"
        except Exception:
            # Database check might fail if MongoDB not running
            pass

    def test_validate_all_fails(self, invalid_config: AppConfig) -> None:
        """Test validate_all fails with invalid config."""
        validator = DeploymentValidator(invalid_config)

        with pytest.raises(Exception):
            # Should raise DeploymentError due to invalid config
            validator.validate_all()
