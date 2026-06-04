"""Tests for operations repository."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.core.config import AppConfig
from src.operations.repository import OperationsRepository


@pytest.fixture
def mock_collection() -> MagicMock:
    """Mock MongoDB collection."""
    return MagicMock()


@pytest.fixture
def config() -> AppConfig:
    """Test configuration."""
    cfg = AppConfig()
    cfg.log_queries = True
    cfg.log_responses = True
    cfg.log_errors = True
    return cfg


class TestOperationsRepository:
    """Test suite for OperationsRepository."""

    def test_initialization(self, mock_collection: MagicMock, config: AppConfig) -> None:
        """Test OperationsRepository initialization."""
        repo = OperationsRepository(mock_collection, config)
        assert repo is not None

    def test_write_query_log(self, mock_collection: MagicMock, config: AppConfig) -> None:
        """Test writing query log."""
        mock_collection.insert_one.return_value.inserted_id = "mock_id"
        repo = OperationsRepository(mock_collection, config)

        result = repo.write_query_log("test query", request_id="req123")

        assert result == "mock_id"
        mock_collection.insert_one.assert_called_once()
        call_args = mock_collection.insert_one.call_args[0][0]
        assert call_args["event"] == "query"
        assert call_args["query"] == "test query"
        assert call_args["request_id"] == "req123"

    def test_write_query_log_disabled(
        self, mock_collection: MagicMock, config: AppConfig
    ) -> None:
        """Test writing query log when disabled."""
        config.log_queries = False
        repo = OperationsRepository(mock_collection, config)

        result = repo.write_query_log("test query")
        assert result is None
        mock_collection.insert_one.assert_not_called()

    def test_write_response_log(self, mock_collection: MagicMock, config: AppConfig) -> None:
        """Test writing response log."""
        mock_collection.insert_one.return_value.inserted_id = "mock_id"
        repo = OperationsRepository(mock_collection, config)

        result = repo.write_response_log("test response", request_id="req123")

        assert result == "mock_id"
        call_args = mock_collection.insert_one.call_args[0][0]
        assert call_args["event"] == "response"
        assert call_args["response"] == "test response"

    def test_write_response_log_disabled(
        self, mock_collection: MagicMock, config: AppConfig
    ) -> None:
        """Test writing response log when disabled."""
        config.log_responses = False
        repo = OperationsRepository(mock_collection, config)

        result = repo.write_response_log("test response")
        assert result is None
        mock_collection.insert_one.assert_not_called()

    def test_write_error_log(self, mock_collection: MagicMock, config: AppConfig) -> None:
        """Test writing error log."""
        mock_collection.insert_one.return_value.inserted_id = "mock_id"
        repo = OperationsRepository(mock_collection, config)

        result = repo.write_error_log(
            "error message",
            error_type="embedding",
            context="test",
            request_id="req123",
        )

        assert result == "mock_id"
        call_args = mock_collection.insert_one.call_args[0][0]
        assert call_args["event"] == "error"
        assert call_args["error_message"] == "error message"
        assert call_args["error_type"] == "embedding"

    def test_write_error_log_disabled(
        self, mock_collection: MagicMock, config: AppConfig
    ) -> None:
        """Test writing error log when disabled."""
        config.log_errors = False
        repo = OperationsRepository(mock_collection, config)

        result = repo.write_error_log("error message")
        assert result is None
        mock_collection.insert_one.assert_not_called()

    def test_write_operation_log(
        self, mock_collection: MagicMock, config: AppConfig
    ) -> None:
        """Test writing operation log."""
        mock_collection.insert_one.return_value.inserted_id = "mock_id"
        repo = OperationsRepository(mock_collection, config)

        result = repo.write_operation_log(
            "health_check",
            status="success",
            details={"mongodb": "healthy"},
        )

        assert result == "mock_id"
        call_args = mock_collection.insert_one.call_args[0][0]
        assert call_args["event"] == "operation"
        assert call_args["operation"] == "health_check"
        assert call_args["status"] == "success"

    def test_write_cost_log(self, mock_collection: MagicMock, config: AppConfig) -> None:
        """Test writing cost log."""
        mock_collection.insert_one.return_value.inserted_id = "mock_id"
        repo = OperationsRepository(mock_collection, config)

        result = repo.write_cost_log(
            cost_type="embedding",
            cost_usd=0.001,
            provider="voyage",
            model="voyage-law-2",
            token_count=1000,
        )

        assert result == "mock_id"
        call_args = mock_collection.insert_one.call_args[0][0]
        assert call_args["event"] == "cost"
        assert call_args["cost_type"] == "embedding"
        assert call_args["cost_usd"] == 0.001

    def test_write_metrics_log(
        self, mock_collection: MagicMock, config: AppConfig
    ) -> None:
        """Test writing metrics log."""
        mock_collection.insert_one.return_value.inserted_id = "mock_id"
        repo = OperationsRepository(mock_collection, config)

        metrics = {"embedding_latency_ms": 100, "requests": 50}
        result = repo.write_metrics_log(metrics)

        assert result == "mock_id"
        call_args = mock_collection.insert_one.call_args[0][0]
        assert call_args["event"] == "metrics"
        assert call_args["metrics"] == metrics

    def test_write_health_check_log(
        self, mock_collection: MagicMock, config: AppConfig
    ) -> None:
        """Test writing health check log."""
        mock_collection.insert_one.return_value.inserted_id = "mock_id"
        repo = OperationsRepository(mock_collection, config)

        status = {"mongodb": "healthy", "overall": "healthy"}
        result = repo.write_health_check_log(status)

        assert result == "mock_id"
        call_args = mock_collection.insert_one.call_args[0][0]
        assert call_args["event"] == "health_check"
        assert call_args["health_status"] == status

    def test_write_monitoring_log(
        self, mock_collection: MagicMock, config: AppConfig
    ) -> None:
        """Test writing monitoring log."""
        mock_collection.insert_one.return_value.inserted_id = "mock_id"
        repo = OperationsRepository(mock_collection, config)

        report = {"connectivity": [], "all_healthy": True}
        result = repo.write_monitoring_log(report)

        assert result == "mock_id"
        call_args = mock_collection.insert_one.call_args[0][0]
        assert call_args["event"] == "monitoring"
        assert call_args["report"] == report

    def test_get_logs_by_event(self, mock_collection: MagicMock, config: AppConfig) -> None:
        """Test retrieving logs by event type."""
        mock_cursor = MagicMock()
        mock_cursor.sort.return_value.limit.return_value = [
            {"event": "error", "timestamp": "2024-01-01"},
        ]
        mock_collection.find.return_value = mock_cursor

        repo = OperationsRepository(mock_collection, config)
        logs = repo.get_logs_by_event("error")

        assert len(logs) == 1
        mock_collection.find.assert_called_once_with({"event": "error"})

    def test_get_logs_by_request(
        self, mock_collection: MagicMock, config: AppConfig
    ) -> None:
        """Test retrieving logs by request ID."""
        mock_cursor = MagicMock()
        mock_cursor.sort.return_value = [
            {"request_id": "req123", "event": "query"},
        ]
        mock_collection.find.return_value = mock_cursor

        repo = OperationsRepository(mock_collection, config)
        logs = repo.get_logs_by_request("req123")

        assert len(logs) == 1
        mock_collection.find.assert_called_once_with({"request_id": "req123"})

    def test_get_recent_logs(self, mock_collection: MagicMock, config: AppConfig) -> None:
        """Test retrieving recent logs."""
        mock_cursor = MagicMock()
        mock_cursor.sort.return_value.limit.return_value = [
            {"event": "query", "timestamp": "2024-01-01"},
        ]
        mock_collection.find.return_value = mock_cursor

        repo = OperationsRepository(mock_collection, config)
        logs = repo.get_recent_logs(limit=10)

        assert len(logs) == 1
        mock_collection.find.assert_called_once_with({})

    def test_get_cost_total(self, mock_collection: MagicMock, config: AppConfig) -> None:
        """Test calculating total costs."""
        mock_collection.aggregate.return_value = [
            {"_id": None, "total": 1.23},
        ]

        repo = OperationsRepository(mock_collection, config)
        total = repo.get_cost_total()

        assert total == 1.23

    def test_get_cost_total_no_costs(
        self, mock_collection: MagicMock, config: AppConfig
    ) -> None:
        """Test calculating total costs when none exist."""
        mock_collection.aggregate.return_value = []

        repo = OperationsRepository(mock_collection, config)
        total = repo.get_cost_total()

        assert total == 0.0

    def test_get_error_count(self, mock_collection: MagicMock, config: AppConfig) -> None:
        """Test counting error logs."""
        mock_collection.count_documents.return_value = 5

        repo = OperationsRepository(mock_collection, config)
        count = repo.get_error_count()

        assert count == 5
        mock_collection.count_documents.assert_called_once_with({"event": "error"})
