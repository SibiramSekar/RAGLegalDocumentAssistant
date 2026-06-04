"""Operations subsystem for the Legal Document Assistant.

Public surface:
    OperationsService   — single entry point for all operational concerns.
    DeploymentValidator — startup validation.
    HealthChecker       — structured health check primitives.
    CostTracker         — provider-independent API cost estimation.
    MetricsCollector    — latency and request metrics.
    SystemMonitor       — connectivity and index auditing.
    LDALogger           — centralised logging helper.
    OperationsRepository— MongoDB persistence for operational events.
"""

from src.operations.cost_tracker import CostSummary, CostTracker, EmbeddingCost, LLMCost
from src.operations.deployment import (
    DeploymentError,
    DeploymentReport,
    DeploymentStatus,
    DeploymentValidator,
    ValidationResult,
)
from src.operations.health_checks import HealthCheckResult, HealthChecker, HealthStatus
from src.operations.logging import LDALogger
from src.operations.metrics import LatencySummary, MetricsCollector, MetricsSummary
from src.operations.monitoring import (
    ConnectivityResult,
    IndexAuditResult,
    MonitoringReport,
    SystemMonitor,
)
from src.operations.repository import OperationsRepository
from src.operations.service import OperationsService

__all__ = [
    "ConnectivityResult",
    "CostSummary",
    "CostTracker",
    "DeploymentError",
    "DeploymentReport",
    "DeploymentStatus",
    "DeploymentValidator",
    "EmbeddingCost",
    "HealthCheckResult",
    "HealthChecker",
    "HealthStatus",
    "IndexAuditResult",
    "LDALogger",
    "LatencySummary",
    "LLMCost",
    "MetricsCollector",
    "MetricsSummary",
    "MonitoringReport",
    "OperationsRepository",
    "OperationsService",
    "SystemMonitor",
    "ValidationResult",
]
