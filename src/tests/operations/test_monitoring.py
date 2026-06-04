"""Tests for system monitoring operations."""

from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.operations.monitoring import SystemMonitor


@pytest.fixture
def config_monitoring_enabled() -> AppConfig:
    """Config with monitoring enabled."""
    cfg = AppConfig()
    cfg.enable_monitoring = True
    cfg.vector_index_name = "vector_index"
    cfg.embedding_dimensions = 1024
    cfg.chunks_collection_name = "chunks"
    cfg.mongodb_uri = "mongodb+srv://test:test@cluster.mongodb.net"
    cfg.mongodb_db_name = "test_db"
    return cfg


@pytest.fixture
def config_monitoring_disabled() -> AppConfig:
    """Config with monitoring disabled."""
    cfg = AppConfig()
    cfg.enable_monitoring = False
    return cfg


class TestSystemMonitor:
    """Test suite for SystemMonitor."""

    def test_initialization(self, config_monitoring_enabled: AppConfig) -> None:
        """Test SystemMonitor initialization."""
        monitor = SystemMonitor(config_monitoring_enabled)
        assert monitor is not None

    def test_check_mongodb_connectivity_disabled(
        self, config_monitoring_disabled: AppConfig
    ) -> None:
        """Test MongoDB connectivity check when monitoring is disabled."""
        monitor = SystemMonitor(config_monitoring_disabled)
        result = monitor.check_mongodb_connectivity()

        assert result.target == "mongodb_atlas"
        assert result.reachable is True
        assert result.error is None

    def test_check_vector_index_disabled(
        self, config_monitoring_disabled: AppConfig
    ) -> None:
        """Test vector index check when monitoring is disabled."""
        monitor = SystemMonitor(config_monitoring_disabled)
        result = monitor.check_vector_index()

        assert result.index_name == config_monitoring_disabled.vector_index_name
        assert result.active is True
        assert result.dimension_match is True

    def test_run_all_disabled(self, config_monitoring_disabled: AppConfig) -> None:
        """Test run_all when monitoring is disabled."""
        monitor = SystemMonitor(config_monitoring_disabled)
        report = monitor.run_all()

        assert report.all_healthy is True
        assert len(report.connectivity) == 0
        assert len(report.index_audits) == 0

    def test_connectivity_result_dataclass(self) -> None:
        """Test ConnectivityResult dataclass."""
        from src.operations.monitoring import ConnectivityResult

        result = ConnectivityResult(
            target="mongodb_atlas",
            reachable=True,
            error=None,
        )

        assert result.target == "mongodb_atlas"
        assert result.reachable is True
        assert result.error is None

    def test_index_audit_result_dataclass(self) -> None:
        """Test IndexAuditResult dataclass."""
        from src.operations.monitoring import IndexAuditResult

        result = IndexAuditResult(
            index_name="vector_index",
            active=True,
            dimension_match=True,
            expected_dimensions=1024,
            error=None,
        )

        assert result.index_name == "vector_index"
        assert result.active is True
        assert result.dimension_match is True
        assert result.expected_dimensions == 1024

    def test_monitoring_report_creation(self) -> None:
        """Test MonitoringReport creation and aggregation."""
        from src.operations.monitoring import ConnectivityResult, IndexAuditResult, MonitoringReport

        connectivity = ConnectivityResult(
            target="mongodb_atlas",
            reachable=True,
        )
        index = IndexAuditResult(
            index_name="vector_index",
            active=True,
            dimension_match=True,
            expected_dimensions=1024,
        )

        report = MonitoringReport(
            connectivity=[connectivity],
            index_audits=[index],
            all_healthy=True,
        )

        assert len(report.connectivity) == 1
        assert len(report.index_audits) == 1
        assert report.all_healthy is True

    def test_monitoring_report_unhealthy(self) -> None:
        """Test MonitoringReport with unhealthy results."""
        from src.operations.monitoring import ConnectivityResult, MonitoringReport

        connectivity = ConnectivityResult(
            target="mongodb_atlas",
            reachable=False,
            error="Connection refused",
        )

        report = MonitoringReport(
            connectivity=[connectivity],
            all_healthy=False,
        )

        assert report.all_healthy is False
