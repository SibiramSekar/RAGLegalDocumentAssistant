"""Deployment validation and initialization for the LDA system.

Implements environment startup checks as described in docs/operations/63_Deployment.md:

1. Configuration validation
2. Dependency validation
3. Database connectivity validation
4. API endpoint validation
5. Runtime readiness checks

DeploymentValidator is intended to run once at application startup before
accepting user requests.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from src.core.config import AppConfig

logger = logging.getLogger(__name__)


class DeploymentStatus(str, Enum):
    """Outcome of a deployment validation step."""

    PASSED = "passed"
    FAILED = "failed"
    WARNING = "warning"


@dataclass
class ValidationResult:
    """Outcome of a single validation step.

    Attributes:
        name: Short identifier for the validation (e.g., ``"config_loaded"``).
        status: Enumerated status (passed, failed, warning).
        detail: Optional human-readable explanation.
    """

    name: str
    status: DeploymentStatus
    detail: Optional[str] = None


@dataclass
class DeploymentReport:
    """Aggregated results from all deployment validation steps.

    Attributes:
        environment: Environment name (e.g., "development", "production").
        version: Application version from config.
        validation_results: List of individual validation outcomes.
        all_passed: ``True`` when every validation passed.
        warnings: List of warning messages.
    """

    environment: str
    version: str
    validation_results: List[ValidationResult] = field(default_factory=list)
    all_passed: bool = True
    warnings: List[str] = field(default_factory=list)


class DeploymentError(Exception):
    """Raised when deployment validation fails critically."""

    pass


class DeploymentValidator:
    """Validates deployment prerequisites and environment readiness.

    Instantiate once at application startup and call ``validate_all()`` to
    execute the full validation suite. Individual checks can be called
    independently for targeted diagnostics.

    Args:
        config: Application configuration.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    # ── Configuration validation ────────────────────────────────────────────

    def check_config_loaded(self) -> ValidationResult:
        """Verify that the application configuration is loaded."""
        try:
            if not self._config:
                return ValidationResult(
                    name="config_loaded",
                    status=DeploymentStatus.FAILED,
                    detail="Configuration object is None",
                )
            logger.debug("Validation: config_loaded passed")
            return ValidationResult(name="config_loaded", status=DeploymentStatus.PASSED)
        except Exception as exc:
            return ValidationResult(
                name="config_loaded",
                status=DeploymentStatus.FAILED,
                detail=str(exc),
            )

    # ── Environment validation ──────────────────────────────────────────────

    def check_environment_valid(self) -> ValidationResult:
        """Verify that the environment is either 'development' or 'production'."""
        valid_envs = {"development", "production"}
        if self._config.environment not in valid_envs:
            return ValidationResult(
                name="environment_valid",
                status=DeploymentStatus.FAILED,
                detail=f"Environment '{self._config.environment}' not in {valid_envs}",
            )
        logger.debug("Validation: environment_valid passed (%s)", self._config.environment)
        return ValidationResult(
            name="environment_valid", status=DeploymentStatus.PASSED
        )

    # ── Dependency validation ───────────────────────────────────────────────

    def check_required_deps_installed(self) -> ValidationResult:
        """Verify that critical Python dependencies are importable."""
        required = ["pymongo", "langchain", "dotenv"]
        missing = []

        for dep in required:
            try:
                __import__(dep)
            except ImportError:
                missing.append(dep)

        if missing:
            return ValidationResult(
                name="required_deps_installed",
                status=DeploymentStatus.FAILED,
                detail=f"Missing required packages: {', '.join(missing)}",
            )

        logger.debug("Validation: required_deps_installed passed")
        return ValidationResult(
            name="required_deps_installed", status=DeploymentStatus.PASSED
        )

    # ── Credentials validation ──────────────────────────────────────────────

    def check_credentials_present(self) -> ValidationResult:
        """Verify that required API keys are configured."""
        missing_keys = []

        if self._config.embedding_provider == "voyage" and not self._config.voyage_api_key:
            missing_keys.append(f"VOYAGE_API_KEY (embedding provider: voyage)")
        elif (
            self._config.embedding_provider == "openai"
            and not self._config.openai_api_key
        ):
            missing_keys.append(f"OPENAI_API_KEY (embedding provider: openai)")
        elif (
            self._config.embedding_provider == "cohere"
            and not self._config.cohere_api_key
        ):
            missing_keys.append(f"COHERE_API_KEY (embedding provider: cohere)")

        if self._config.llm_provider == "openai" and not self._config.openai_api_key:
            if "OPENAI_API_KEY" not in missing_keys:
                missing_keys.append(f"OPENAI_API_KEY (LLM provider: openai)")
        elif self._config.llm_provider == "anthropic" and not self._config.anthropic_api_key:
            missing_keys.append(f"ANTHROPIC_API_KEY (LLM provider: anthropic)")
        elif self._config.llm_provider == "gemini" and not self._config.gemini_api_key:
            missing_keys.append(f"GEMINI_API_KEY (LLM provider: gemini)")

        if not self._config.mongodb_uri:
            missing_keys.append("MONGODB_URI")
        if not self._config.mongodb_db_name:
            missing_keys.append("MONGODB_DB_NAME")

        if missing_keys:
            return ValidationResult(
                name="credentials_present",
                status=DeploymentStatus.FAILED,
                detail=f"Missing credentials: {', '.join(missing_keys)}",
            )

        logger.debug("Validation: credentials_present passed")
        return ValidationResult(
            name="credentials_present", status=DeploymentStatus.PASSED
        )

    # ── Configuration consistency ───────────────────────────────────────────

    def check_configuration_consistency(self) -> ValidationResult:
        """Verify that configuration values are consistent and valid."""
        issues = []

        if self._config.embedding_dimensions <= 0:
            issues.append("embedding_dimensions must be positive")
        if self._config.chunk_size <= 0:
            issues.append("chunk_size must be positive")
        if self._config.chunk_overlap < 0:
            issues.append("chunk_overlap must be non-negative")
        if self._config.chunk_overlap >= self._config.chunk_size:
            issues.append("chunk_overlap must be less than chunk_size")
        if self._config.top_k <= 0:
            issues.append("top_k must be positive")
        if self._config.temperature < 0.0 or self._config.temperature > 2.0:
            issues.append("temperature must be between 0 and 2")
        if self._config.max_output_tokens <= 0:
            issues.append("max_output_tokens must be positive")

        if issues:
            return ValidationResult(
                name="configuration_consistency",
                status=DeploymentStatus.FAILED,
                detail="; ".join(issues),
            )

        logger.debug("Validation: configuration_consistency passed")
        return ValidationResult(
            name="configuration_consistency", status=DeploymentStatus.PASSED
        )

    # ── Database connectivity ───────────────────────────────────────────────

    def check_database_connectivity(self) -> ValidationResult:
        """Verify that MongoDB Atlas is reachable."""
        try:
            from src.storage.mongodb import MongoDBClient

            MongoDBClient.ping(self._config)
            logger.debug("Validation: database_connectivity passed")
            return ValidationResult(
                name="database_connectivity", status=DeploymentStatus.PASSED
            )
        except Exception as exc:
            return ValidationResult(
                name="database_connectivity",
                status=DeploymentStatus.FAILED,
                detail=f"MongoDB connection failed: {exc}",
            )

    # ── Aggregate validation ────────────────────────────────────────────────

    def validate_all(self) -> DeploymentReport:
        """Execute all deployment validation checks.

        Returns:
            DeploymentReport with all validation results. If any critical
            check fails, ``all_passed`` is False; warnings do not affect it.

        Raises:
            DeploymentError: If critical validations fail and the system
                should not start.
        """
        results: List[ValidationResult] = [
            self.check_config_loaded(),
            self.check_environment_valid(),
            self.check_required_deps_installed(),
            self.check_credentials_present(),
            self.check_configuration_consistency(),
            self.check_database_connectivity(),
        ]

        failed = [r for r in results if r.status == DeploymentStatus.FAILED]
        warnings = [r for r in results if r.status == DeploymentStatus.WARNING]

        report = DeploymentReport(
            environment=self._config.environment,
            version=self._config.version,
            validation_results=results,
            all_passed=len(failed) == 0,
            warnings=[w.detail or w.name for w in warnings],
        )

        for result in results:
            if result.status == DeploymentStatus.PASSED:
                logger.info("✓ %s", result.name)
            elif result.status == DeploymentStatus.FAILED:
                logger.error("✗ %s: %s", result.name, result.detail)
            elif result.status == DeploymentStatus.WARNING:
                logger.warning("⚠ %s: %s", result.name, result.detail)

        if not report.all_passed:
            error_details = "\n".join(
                [f"  - {r.name}: {r.detail}" for r in failed]
            )
            raise DeploymentError(
                f"Deployment validation failed:\n{error_details}"
            )

        logger.info(
            "Deployment validation complete: environment=%s version=%s all_passed=%s",
            self._config.environment,
            self._config.version,
            report.all_passed,
        )
        return report
