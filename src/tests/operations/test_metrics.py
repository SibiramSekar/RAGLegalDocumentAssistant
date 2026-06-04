"""Tests for metrics collection operations."""

from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.operations.metrics import MetricsCollector, LatencySummary


@pytest.fixture
def config_metrics_enabled() -> AppConfig:
    """Config with metrics enabled."""
    cfg = AppConfig()
    cfg.enable_metrics = True
    return cfg


@pytest.fixture
def config_metrics_disabled() -> AppConfig:
    """Config with metrics disabled."""
    cfg = AppConfig()
    cfg.enable_metrics = False
    return cfg


class TestMetricsCollector:
    """Test suite for MetricsCollector."""

    def test_initialization(self, config_metrics_enabled: AppConfig) -> None:
        """Test MetricsCollector initialization."""
        collector = MetricsCollector(config_metrics_enabled)
        assert collector is not None

    def test_record_request_enabled(self, config_metrics_enabled: AppConfig) -> None:
        """Test recording requests when enabled."""
        collector = MetricsCollector(config_metrics_enabled)
        collector.record_request()
        collector.record_request()

        summary = collector.get_summary()
        assert summary.request_count == 2

    def test_record_request_disabled(self, config_metrics_disabled: AppConfig) -> None:
        """Test recording requests when disabled."""
        collector = MetricsCollector(config_metrics_disabled)
        collector.record_request()
        collector.record_request()

        summary = collector.get_summary()
        assert summary.request_count == 0

    def test_record_embedding_latency(self, config_metrics_enabled: AppConfig) -> None:
        """Test recording embedding latency."""
        collector = MetricsCollector(config_metrics_enabled)
        collector.record_embedding_latency(100.0)
        collector.record_embedding_latency(200.0)

        summary = collector.get_summary()
        assert summary.embedding_latency.count == 2
        assert summary.embedding_latency.min_ms == 100.0
        assert summary.embedding_latency.max_ms == 200.0
        assert summary.embedding_latency.avg_ms == 150.0
        assert summary.embedding_latency.total_ms == 300.0

    def test_record_retrieval_latency(self, config_metrics_enabled: AppConfig) -> None:
        """Test recording retrieval latency."""
        collector = MetricsCollector(config_metrics_enabled)
        collector.record_retrieval_latency(50.0)
        collector.record_retrieval_latency(75.0)

        summary = collector.get_summary()
        assert summary.retrieval_latency.count == 2
        assert summary.retrieval_latency.avg_ms == 62.5

    def test_record_generation_latency(self, config_metrics_enabled: AppConfig) -> None:
        """Test recording generation latency."""
        collector = MetricsCollector(config_metrics_enabled)
        collector.record_generation_latency(500.0)
        collector.record_generation_latency(600.0)

        summary = collector.get_summary()
        assert summary.generation_latency.count == 2
        assert summary.generation_latency.avg_ms == 550.0

    def test_record_db_latency(self, config_metrics_enabled: AppConfig) -> None:
        """Test recording database latency."""
        collector = MetricsCollector(config_metrics_enabled)
        collector.record_db_latency(25.0)
        collector.record_db_latency(35.0)

        summary = collector.get_summary()
        assert summary.db_latency.count == 2
        assert summary.db_latency.avg_ms == 30.0

    def test_record_error_enabled(self, config_metrics_enabled: AppConfig) -> None:
        """Test recording errors when enabled."""
        collector = MetricsCollector(config_metrics_enabled)
        collector.record_error("embedding")
        collector.record_error("retrieval")
        collector.record_error("embedding")

        summary = collector.get_summary()
        assert summary.error_count == 3
        assert summary.error_breakdown["embedding"] == 2
        assert summary.error_breakdown["retrieval"] == 1

    def test_record_error_disabled(self, config_metrics_disabled: AppConfig) -> None:
        """Test recording errors when disabled."""
        collector = MetricsCollector(config_metrics_disabled)
        collector.record_error("embedding")
        collector.record_error("retrieval")

        summary = collector.get_summary()
        assert summary.error_count == 0

    def test_error_rate_calculation(self, config_metrics_enabled: AppConfig) -> None:
        """Test error rate calculation."""
        collector = MetricsCollector(config_metrics_enabled)
        collector.record_request()
        collector.record_request()
        collector.record_request()
        collector.record_request()
        collector.record_request()
        collector.record_error("general")

        summary = collector.get_summary()
        assert summary.error_rate == pytest.approx(0.2, rel=0.01)

    def test_empty_latency_summary(self, config_metrics_enabled: AppConfig) -> None:
        """Test latency summary when no data recorded."""
        collector = MetricsCollector(config_metrics_enabled)
        summary = collector.get_summary()

        assert summary.embedding_latency.count == 0
        assert summary.embedding_latency.avg_ms == 0.0

    def test_reset(self, config_metrics_enabled: AppConfig) -> None:
        """Test resetting metrics collector."""
        collector = MetricsCollector(config_metrics_enabled)
        collector.record_request()
        collector.record_request()
        collector.record_embedding_latency(100.0)
        collector.record_error("general")

        summary = collector.get_summary()
        assert summary.request_count == 2
        assert summary.error_count == 1

        collector.reset()
        summary = collector.get_summary()
        assert summary.request_count == 0
        assert summary.error_count == 0
        assert summary.embedding_latency.count == 0

    def test_latency_summary_dataclass(self) -> None:
        """Test LatencySummary dataclass."""
        summary = LatencySummary(
            stage="embedding",
            count=5,
            total_ms=500.0,
            min_ms=50.0,
            max_ms=150.0,
            avg_ms=100.0,
        )

        assert summary.stage == "embedding"
        assert summary.count == 5
        assert summary.total_ms == 500.0
        assert summary.avg_ms == 100.0

    def test_concurrent_recording(self, config_metrics_enabled: AppConfig) -> None:
        """Test thread-safety of metrics recording."""
        import threading

        collector = MetricsCollector(config_metrics_enabled)

        def record_metrics() -> None:
            for _ in range(10):
                collector.record_request()
                collector.record_embedding_latency(100.0)
                collector.record_error("test")

        threads = [threading.Thread(target=record_metrics) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        summary = collector.get_summary()
        assert summary.request_count == 50
        assert summary.error_count == 50
        assert summary.embedding_latency.count == 50
