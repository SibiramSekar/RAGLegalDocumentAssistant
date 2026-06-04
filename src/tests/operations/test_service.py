"""Tests for operations service."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.core.config import AppConfig
from src.operations.service import OperationsService


@pytest.fixture
def config() -> AppConfig:
    """Test configuration."""
    cfg = AppConfig()
    cfg.enable_metrics = True
    cfg.track_embedding_costs = True
    cfg.track_llm_costs = True
    cfg.track_total_costs = True
    cfg.enable_health_checks = True
    cfg.enable_monitoring = True
    cfg.log_level = "INFO"
    cfg.log_queries = True
    cfg.log_responses = True
    cfg.log_errors = True
    cfg.environment = "development"
    cfg.version = "1.0.0"
    cfg.embedding_dimensions = 1024
    cfg.top_k = 10
    cfg.mongodb_uri = "mongodb://test"
    cfg.mongodb_db_name = "test_db"
    return cfg


class TestOperationsService:
    """Test suite for OperationsService."""

    @patch("src.operations.service.MongoDBClient.get_database")
    @patch("src.operations.service.CollectionManager.get_logs_collection")
    def test_initialization(
        self,
        mock_get_logs_col: MagicMock,
        mock_get_db: MagicMock,
        config: AppConfig,
    ) -> None:
        """Test OperationsService initialization."""
        mock_get_logs_col.return_value = MagicMock()
        mock_get_db.return_value = MagicMock()

        service = OperationsService(config)
        assert service is not None

    @patch("src.operations.service.MongoDBClient.get_database")
    @patch("src.operations.service.CollectionManager.get_logs_collection")
    def test_start_request(
        self,
        mock_get_logs_col: MagicMock,
        mock_get_db: MagicMock,
        config: AppConfig,
    ) -> None:
        """Test starting a request generates request ID."""
        mock_get_logs_col.return_value = MagicMock()
        mock_get_db.return_value = MagicMock()

        service = OperationsService(config)
        request_id = service.start_request()

        assert request_id is not None
        assert isinstance(request_id, str)
        assert len(request_id) > 0

    @patch("src.operations.service.MongoDBClient.get_database")
    @patch("src.operations.service.CollectionManager.get_logs_collection")
    def test_record_request(
        self,
        mock_get_logs_col: MagicMock,
        mock_get_db: MagicMock,
        config: AppConfig,
    ) -> None:
        """Test recording requests."""
        mock_get_logs_col.return_value = MagicMock()
        mock_get_db.return_value = MagicMock()

        service = OperationsService(config)
        service.record_request()
        service.record_request()

        metrics = service.get_metrics_summary()
        assert metrics.request_count == 2

    @patch("src.operations.service.MongoDBClient.get_database")
    @patch("src.operations.service.CollectionManager.get_logs_collection")
    def test_record_latencies(
        self,
        mock_get_logs_col: MagicMock,
        mock_get_db: MagicMock,
        config: AppConfig,
    ) -> None:
        """Test recording latencies."""
        mock_get_logs_col.return_value = MagicMock()
        mock_get_db.return_value = MagicMock()

        service = OperationsService(config)
        service.record_embedding_latency(100.0)
        service.record_retrieval_latency(50.0)
        service.record_generation_latency(500.0)
        service.record_db_latency(25.0)

        metrics = service.get_metrics_summary()
        assert metrics.embedding_latency.count == 1
        assert metrics.retrieval_latency.count == 1
        assert metrics.generation_latency.count == 1
        assert metrics.db_latency.count == 1

    @patch("src.operations.service.MongoDBClient.get_database")
    @patch("src.operations.service.CollectionManager.get_logs_collection")
    def test_record_error(
        self,
        mock_get_logs_col: MagicMock,
        mock_get_db: MagicMock,
        config: AppConfig,
    ) -> None:
        """Test recording errors."""
        mock_get_logs_col.return_value = MagicMock()
        mock_get_db.return_value = MagicMock()

        service = OperationsService(config)
        service.record_error("embedding")
        service.record_error("retrieval")

        metrics = service.get_metrics_summary()
        assert metrics.error_count == 2

    @patch("src.operations.service.MongoDBClient.get_database")
    @patch("src.operations.service.CollectionManager.get_logs_collection")
    def test_record_embedding_tokens(
        self,
        mock_get_logs_col: MagicMock,
        mock_get_db: MagicMock,
        config: AppConfig,
    ) -> None:
        """Test recording embedding tokens."""
        mock_get_logs_col.return_value = MagicMock()
        mock_get_db.return_value = MagicMock()

        service = OperationsService(config)
        service.record_embedding_tokens("voyage", "voyage-law-2", 1000)

        cost_summary = service.get_cost_summary()
        assert cost_summary.embedding_token_count == 1000
        assert cost_summary.total_embedding_cost_usd > 0

    @patch("src.operations.service.MongoDBClient.get_database")
    @patch("src.operations.service.CollectionManager.get_logs_collection")
    def test_record_llm_tokens(
        self,
        mock_get_logs_col: MagicMock,
        mock_get_db: MagicMock,
        config: AppConfig,
    ) -> None:
        """Test recording LLM tokens."""
        mock_get_logs_col.return_value = MagicMock()
        mock_get_db.return_value = MagicMock()

        service = OperationsService(config)
        service.record_llm_tokens("openai", "gpt-4o", 1000, 500)

        cost_summary = service.get_cost_summary()
        assert cost_summary.llm_input_token_count == 1000
        assert cost_summary.llm_output_token_count == 500

    @patch("src.operations.service.MongoDBClient.get_database")
    @patch("src.operations.service.CollectionManager.get_logs_collection")
    def test_health_check(
        self,
        mock_get_logs_col: MagicMock,
        mock_get_db: MagicMock,
        config: AppConfig,
    ) -> None:
        """Test health check."""
        mock_get_logs_col.return_value = MagicMock()
        mock_get_db.return_value = MagicMock()

        service = OperationsService(config)
        health_status = service.health_check()

        assert "overall" in health_status

    @patch("src.operations.service.MongoDBClient.get_database")
    @patch("src.operations.service.CollectionManager.get_logs_collection")
    def test_reset_metrics(
        self,
        mock_get_logs_col: MagicMock,
        mock_get_db: MagicMock,
        config: AppConfig,
    ) -> None:
        """Test resetting metrics."""
        mock_get_logs_col.return_value = MagicMock()
        mock_get_db.return_value = MagicMock()

        service = OperationsService(config)
        service.record_request()
        service.record_request()

        metrics = service.get_metrics_summary()
        assert metrics.request_count == 2

        service.reset_metrics()
        metrics = service.get_metrics_summary()
        assert metrics.request_count == 0

    @patch("src.operations.service.MongoDBClient.get_database")
    @patch("src.operations.service.CollectionManager.get_logs_collection")
    def test_reset_costs(
        self,
        mock_get_logs_col: MagicMock,
        mock_get_db: MagicMock,
        config: AppConfig,
    ) -> None:
        """Test resetting costs."""
        mock_get_logs_col.return_value = MagicMock()
        mock_get_db.return_value = MagicMock()

        service = OperationsService(config)
        service.record_embedding_tokens("voyage", "voyage-law-2", 1000)

        cost_summary = service.get_cost_summary()
        assert cost_summary.total_cost_usd > 0

        service.reset_costs()
        cost_summary = service.get_cost_summary()
        assert cost_summary.total_cost_usd == 0.0

    @patch("src.operations.service.MongoDBClient.get_database")
    @patch("src.operations.service.CollectionManager.get_logs_collection")
    def test_configure_logging(
        self,
        mock_get_logs_col: MagicMock,
        mock_get_db: MagicMock,
        config: AppConfig,
    ) -> None:
        """Test static logging configuration."""
        mock_get_logs_col.return_value = MagicMock()
        mock_get_db.return_value = MagicMock()

        OperationsService.configure_logging(config)
        # Should not raise

    @patch("src.operations.service.MongoDBClient.get_database")
    @patch("src.operations.service.CollectionManager.get_logs_collection")
    def test_shutdown(
        self,
        mock_get_logs_col: MagicMock,
        mock_get_db: MagicMock,
        config: AppConfig,
    ) -> None:
        """Test service shutdown."""
        mock_get_logs_col.return_value = MagicMock()
        mock_get_db.return_value = MagicMock()

        service = OperationsService(config)
        service.shutdown()
        # Should not raise
