"""Health check implementations for the LDA operations layer.

Each check targets one critical system component and returns a structured
``HealthCheckResult``.  ``HealthChecker.run_all()`` aggregates all results
into a JSON-serialisable dict that includes an ``overall`` status field.

All checks are read-only — they observe system state without modifying it.
Checks are no-ops (nominal healthy) when ``config.enable_health_checks``
is ``False``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional

from src.core.config import AppConfig

logger = logging.getLogger(__name__)

_LLM_KEY_MAP_ATTR = {
    "openai": "openai_api_key",
    "anthropic": "anthropic_api_key",
    "gemini": "gemini_api_key",
}

_EMBEDDING_KEY_MAP_ATTR = {
    "voyage": "voyage_api_key",
    "openai": "openai_api_key",
    "cohere": "cohere_api_key",
}


class HealthStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass
class HealthCheckResult:
    """Outcome of a single named health check.

    Attributes:
        name: Short identifier for the check (e.g. ``"mongodb"``).
        status: Enumerated status value.
        detail: Optional human-readable explanation for non-healthy states.
    """

    name: str
    status: HealthStatus
    detail: Optional[str] = None


class HealthChecker:
    """Runs structured health checks against all critical system components.

    Individual checks can be called independently for targeted diagnostics.
    ``run_all()`` executes every check and aggregates results.

    Args:
        config: Application configuration.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    # ── Individual checks ────────────────────────────────────────────────────

    def check_mongodb(self) -> HealthCheckResult:
        """Verify MongoDB Atlas connectivity via an admin ping command."""
        try:
            from src.storage.mongodb import MongoDBClient
            MongoDBClient.ping(self._config)
            logger.debug("Health check [mongodb]: healthy")
            return HealthCheckResult(name="mongodb", status=HealthStatus.HEALTHY)
        except Exception as exc:
            logger.warning("Health check [mongodb]: unhealthy — %s", exc)
            return HealthCheckResult(
                name="mongodb",
                status=HealthStatus.UNHEALTHY,
                detail=str(exc),
            )

    def check_retrieval_readiness(self) -> HealthCheckResult:
        """Verify that the configured embedding provider API key is present."""
        provider = self._config.embedding_provider
        key_attr = _EMBEDDING_KEY_MAP_ATTR.get(provider)
        if key_attr is not None:
            api_key = getattr(self._config, key_attr, None)
            if not api_key:
                return HealthCheckResult(
                    name="retrieval",
                    status=HealthStatus.UNHEALTHY,
                    detail=f"API key for embedding provider '{provider}' is not configured",
                )
        return HealthCheckResult(name="retrieval", status=HealthStatus.HEALTHY)

    def check_generation_readiness(self) -> HealthCheckResult:
        """Verify that the configured LLM provider API key is present."""
        provider = self._config.llm_provider
        key_attr = _LLM_KEY_MAP_ATTR.get(provider)
        if key_attr is not None:
            api_key = getattr(self._config, key_attr, None)
            if not api_key:
                return HealthCheckResult(
                    name="generation",
                    status=HealthStatus.UNHEALTHY,
                    detail=f"API key for LLM provider '{provider}' is not configured",
                )
        return HealthCheckResult(name="generation", status=HealthStatus.HEALTHY)

    def check_configuration(self) -> HealthCheckResult:
        """Validate that critical configuration values are present and consistent."""
        issues: List[str] = []

        if not self._config.mongodb_uri:
            issues.append("MONGODB_URI not set")
        if not self._config.mongodb_db_name:
            issues.append("MONGODB_DB_NAME not set")
        if self._config.embedding_dimensions <= 0:
            issues.append("embedding_dimensions must be positive")
        if self._config.top_k <= 0:
            issues.append("top_k must be positive")

        if issues:
            return HealthCheckResult(
                name="configuration",
                status=HealthStatus.UNHEALTHY,
                detail="; ".join(issues),
            )
        return HealthCheckResult(name="configuration", status=HealthStatus.HEALTHY)

    # ── Aggregate ────────────────────────────────────────────────────────────

    def run_all(self) -> Dict[str, str]:
        """Execute all health checks and return a structured status mapping.

        Returns:
            Dict with one key per check name plus an ``"overall"`` key.
            Values are ``"healthy"`` or ``"unhealthy"``.

        Example::

            {
                "configuration": "healthy",
                "mongodb": "healthy",
                "retrieval": "healthy",
                "generation": "healthy",
                "overall": "healthy",
            }
        """
        if not self._config.enable_health_checks:
            logger.debug("Health checks disabled — returning nominal status")
            return {"overall": HealthStatus.HEALTHY.value}

        results: List[HealthCheckResult] = [
            self.check_configuration(),
            self.check_mongodb(),
            self.check_retrieval_readiness(),
            self.check_generation_readiness(),
        ]

        output: Dict[str, str] = {}
        for result in results:
            output[result.name] = result.status.value
            if result.status != HealthStatus.HEALTHY and result.detail:
                logger.warning(
                    "Health check [%s]: %s — %s",
                    result.name,
                    result.status.value,
                    result.detail,
                )
            else:
                logger.debug("Health check [%s]: %s", result.name, result.status.value)

        overall = (
            HealthStatus.HEALTHY
            if all(r.status == HealthStatus.HEALTHY for r in results)
            else HealthStatus.UNHEALTHY
        )
        output["overall"] = overall.value
        logger.info("Health checks complete: overall=%s", overall.value)
        return output
