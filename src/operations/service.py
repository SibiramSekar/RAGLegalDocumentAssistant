"""OperationsService — primary entry point for the operations subsystem.

Coordinates startup validation, ongoing monitoring, health checks, cost tracking,
metrics collection, and operational reporting. The operations layer observes
system behaviour without modifying business logic.

Expected usage:
    1. At startup: ``OperationsService.validate_deployment()``.
    2. During request handling: record metrics/costs via the service instance.
    3. On-demand: ``service.health_check()`` or ``service.run_monitoring()``.
    4. For reporting: ``service.get_cost_summary()`` or ``service.get_metrics()``.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, Optional

from src.core.config import AppConfig
from src.operations.cost_tracker import CostTracker, CostSummary
from src.operations.deployment import DeploymentReport, DeploymentValidator
from src.operations.health_checks import HealthChecker
from src.operations.logging import LDALogger
from src.operations.metrics import MetricsCollector, MetricsSummary
from src.operations.monitoring import MonitoringReport, SystemMonitor
from src.operations.repository import OperationsRepository
from src.storage.collections import CollectionManager
from src.storage.mongodb import MongoDBClient

logger = logging.getLogger(__name__)


class OperationsService:
    """Orchestrates all operational concerns for the LDA system.

    Instantiate once at application startup after configuration is loaded
    and MongoDBClient is initialized. Share the instance across the process.

    Args:
        config: Application configuration.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._request_id: Optional[str] = None

        self._health_checker = HealthChecker(config)
        self._system_monitor = SystemMonitor(config)
        self._deployment_validator = DeploymentValidator(config)
        self._metrics_collector = MetricsCollector(config)
        self._cost_tracker = CostTracker(config)

        self._repository: Optional[OperationsRepository] = None
        self._initialise_repository()

        logger.info("OperationsService initialized")

    # ── Initialization ───────────────────────────────────────────────────────

    def _initialise_repository(self) -> None:
        """Initialize the operations repository for logging."""
        try:
            db = MongoDBClient.get_database(self._config)
            logs_col = CollectionManager.get_logs_collection(db, self._config)
            self._repository = OperationsRepository(logs_col, self._config)
            logger.debug("Operations repository initialized")
        except Exception as exc:
            logger.warning("Failed to initialize operations repository: %s", exc)
            self._repository = None

    # ── Deployment validation (startup) ──────────────────────────────────────

    def validate_deployment(self) -> DeploymentReport:
        """Execute full deployment validation suite.

        Called once at application startup before serving requests.

        Returns:
            DeploymentReport with all validation results.

        Raises:
            DeploymentError: If critical validations fail.
        """
        logger.info("Starting deployment validation...")
        report = self._deployment_validator.validate_all()

        if self._repository:
            self._repository.write_operation_log(
                operation="deployment_validation",
                status="success" if report.all_passed else "failure",
                details={
                    "environment": report.environment,
                    "version": report.version,
                    "passed": sum(1 for r in report.validation_results
                                  if r.status.value == "passed"),
                    "failed": sum(1 for r in report.validation_results
                                  if r.status.value == "failed"),
                },
            )
        return report

    # ── Health checks ────────────────────────────────────────────────────────

    def health_check(self, request_id: Optional[str] = None) -> Dict[str, str]:
        """Run all health checks and return structured status.

        Args:
            request_id: Optional correlation ID.

        Returns:
            Dictionary mapping component names to health status values.

        Example::

            {
                "configuration": "healthy",
                "mongodb": "healthy",
                "retrieval": "healthy",
                "generation": "healthy",
                "overall": "healthy",
            }
        """
        rid = request_id or str(uuid.uuid4())
        logger.info("Running health checks: request_id=%s", rid)

        status = self._health_checker.run_all()

        if self._repository:
            self._repository.write_health_check_log(status, rid)

        return status

    # ── Monitoring ───────────────────────────────────────────────────────────

    def run_monitoring(self, request_id: Optional[str] = None) -> MonitoringReport:
        """Execute all monitoring checks (connectivity, index audits).

        Args:
            request_id: Optional correlation ID.

        Returns:
            MonitoringReport with connectivity and index audit results.
        """
        rid = request_id or str(uuid.uuid4())
        logger.info("Running monitoring checks: request_id=%s", rid)

        report = self._system_monitor.run_all()

        if self._repository:
            self._repository.write_monitoring_log(
                {
                    "connectivity": [
                        {
                            "target": c.target,
                            "reachable": c.reachable,
                            "error": c.error,
                        }
                        for c in report.connectivity
                    ],
                    "index_audits": [
                        {
                            "index_name": idx.index_name,
                            "active": idx.active,
                            "dimension_match": idx.dimension_match,
                            "expected_dimensions": idx.expected_dimensions,
                            "error": idx.error,
                        }
                        for idx in report.index_audits
                    ],
                    "all_healthy": report.all_healthy,
                },
                rid,
            )

        return report

    # ── Metrics tracking ─────────────────────────────────────────────────────

    def start_request(self) -> str:
        """Generate and store a request ID for the current operation.

        Call at the start of each user request to enable correlation of logs,
        metrics, and costs across subsystems.

        Returns:
            A unique request ID string.
        """
        self._request_id = str(uuid.uuid4())
        logger.debug("Request started: request_id=%s", self._request_id)
        return self._request_id

    def end_request(self) -> None:
        """Mark the end of a request and log final metrics/costs.

        Collects final metrics and cost summaries and writes them to the
        operations log.
        """
        if not self._request_id:
            return

        rid = self._request_id
        logger.debug("Request ending: request_id=%s", rid)

        if self._config.enable_metrics:
            metrics = self.get_metrics_summary()
            if self._repository:
                self._repository.write_metrics_log(
                    {
                        "request_count": metrics.request_count,
                        "error_count": metrics.error_count,
                        "error_rate": metrics.error_rate,
                        "embedding_latency_avg_ms": metrics.embedding_latency.avg_ms,
                        "retrieval_latency_avg_ms": metrics.retrieval_latency.avg_ms,
                        "generation_latency_avg_ms": metrics.generation_latency.avg_ms,
                        "db_latency_avg_ms": metrics.db_latency.avg_ms,
                    },
                    rid,
                )

        if self._config.track_total_costs:
            cost_summary = self.get_cost_summary()
            if cost_summary.total_cost_usd > 0:
                if self._repository:
                    self._repository.write_operation_log(
                        operation="request_complete",
                        status="success",
                        details={
                            "embedding_cost_usd": cost_summary.total_embedding_cost_usd,
                            "llm_cost_usd": cost_summary.total_llm_cost_usd,
                            "total_cost_usd": cost_summary.total_cost_usd,
                        },
                        request_id=rid,
                    )

        self._request_id = None

    def record_request(self) -> None:
        """Increment the global request counter."""
        self._metrics_collector.record_request()

    def record_embedding_latency(self, elapsed_ms: float) -> None:
        """Record latency for an embedding API call."""
        self._metrics_collector.record_embedding_latency(elapsed_ms)

    def record_retrieval_latency(self, elapsed_ms: float) -> None:
        """Record latency for a retrieval operation."""
        self._metrics_collector.record_retrieval_latency(elapsed_ms)

    def record_generation_latency(self, elapsed_ms: float) -> None:
        """Record latency for an LLM generation call."""
        self._metrics_collector.record_generation_latency(elapsed_ms)

    def record_db_latency(self, elapsed_ms: float) -> None:
        """Record latency for a database operation."""
        self._metrics_collector.record_db_latency(elapsed_ms)

    def record_error(self, error_type: str = "general") -> None:
        """Record an error event."""
        self._metrics_collector.record_error(error_type)
        if self._repository:
            self._repository.write_error_log(
                error_message=f"Error: {error_type}",
                error_type=error_type,
                request_id=self._request_id,
            )

    def record_embedding_tokens(
        self,
        provider: str,
        model: str,
        token_count: int,
    ) -> None:
        """Record tokens consumed by an embedding API call.

        Args:
            provider: Embedding provider name.
            model: Specific model used.
            token_count: Number of tokens consumed.
        """
        cost_record = self._cost_tracker.record_embedding_tokens(
            provider, model, token_count
        )
        if cost_record and self._repository:
            self._repository.write_cost_log(
                cost_type="embedding",
                cost_usd=cost_record.estimated_cost_usd,
                provider=provider,
                model=model,
                token_count=token_count,
                request_id=self._request_id,
            )

    def record_llm_tokens(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        """Record tokens consumed by an LLM generation call.

        Args:
            provider: LLM provider name.
            model: Specific model used.
            input_tokens: Number of input tokens.
            output_tokens: Number of output tokens.
        """
        cost_record = self._cost_tracker.record_llm_tokens(
            provider, model, input_tokens, output_tokens
        )
        if cost_record and self._repository:
            self._repository.write_cost_log(
                cost_type="llm",
                cost_usd=cost_record.estimated_cost_usd,
                provider=provider,
                model=model,
                token_count=input_tokens + output_tokens,
                request_id=self._request_id,
            )

    # ── Reporting ────────────────────────────────────────────────────────────

    def get_metrics_summary(self) -> MetricsSummary:
        """Get current metrics snapshot."""
        return self._metrics_collector.get_summary()

    def get_cost_summary(self) -> CostSummary:
        """Get current cost summary."""
        return self._cost_tracker.get_summary()

    def reset_metrics(self) -> None:
        """Reset all collected metrics to zero (testing)."""
        self._metrics_collector.reset()
        logger.info("Metrics reset")

    def reset_costs(self) -> None:
        """Reset all tracked costs to zero (testing)."""
        self._cost_tracker.reset()
        logger.info("Cost tracker reset")

    # ── Utility ──────────────────────────────────────────────────────────────

    @staticmethod
    def configure_logging(config: AppConfig) -> None:
        """Configure the application logger (call once at startup).

        Args:
            config: Application configuration.
        """
        LDALogger.configure(config)

    def shutdown(self) -> None:
        """Clean up resources before application exit."""
        logger.info("OperationsService shutting down")
        self._repository = None
