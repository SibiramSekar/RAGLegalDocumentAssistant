"""Repository layer for operational events stored in MongoDB.

Encapsulates all write operations for operational logs, health check results,
monitoring reports, and cost tracking data. All MongoDB interactions for the
operations layer go through this repository.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from bson import ObjectId
from pymongo.collection import Collection

from src.core.config import AppConfig

logger = logging.getLogger(__name__)


class OperationsRepository:
    """CRUD operations for operational events in the ``logs`` collection.

    Args:
        collection: The MongoDB logs collection.
        config: Application configuration.
    """

    def __init__(
        self, collection: Collection, config: AppConfig  # type: ignore[type-arg]
    ) -> None:
        self._col = collection
        self._config = config

    # ── Query logging ────────────────────────────────────────────────────────

    def write_query_log(
        self,
        query: str,
        request_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> ObjectId:
        """Log a user query for audit and analysis.

        Args:
            query: The raw query string.
            request_id: Optional correlation ID for this request.
            user_id: Optional user identifier.

        Returns:
            ObjectId of the inserted log entry.
        """
        if not self._config.log_queries:
            return None

        entry = {
            "event": "query",
            "timestamp": datetime.utcnow(),
            "query": query,
            "request_id": request_id,
            "user_id": user_id,
        }
        result = self._col.insert_one(entry)
        logger.debug("Query logged: request_id=%s", request_id)
        return result.inserted_id

    # ── Response logging ─────────────────────────────────────────────────────

    def write_response_log(
        self,
        response: str,
        request_id: Optional[str] = None,
        source: str = "generation",
    ) -> Optional[ObjectId]:
        """Log an LLM response.

        Args:
            response: The generated response text.
            request_id: Optional correlation ID for this request.
            source: Where the response came from (``"generation"`` or ``"retrieval"``).

        Returns:
            ObjectId of the inserted log entry if enabled; None otherwise.
        """
        if not self._config.log_responses:
            return None

        entry = {
            "event": "response",
            "timestamp": datetime.utcnow(),
            "response": response,
            "request_id": request_id,
            "source": source,
        }
        result = self._col.insert_one(entry)
        logger.debug("Response logged: request_id=%s source=%s", request_id, source)
        return result.inserted_id

    # ── Error logging ────────────────────────────────────────────────────────

    def write_error_log(
        self,
        error_message: str,
        error_type: str = "general",
        context: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> Optional[ObjectId]:
        """Log an error event.

        Args:
            error_message: Human-readable error description.
            error_type: Category of error (e.g., ``"embedding"``, ``"retrieval"``).
            context: Optional context about what operation was underway.
            request_id: Optional correlation ID.

        Returns:
            ObjectId of the inserted log entry if enabled; None otherwise.
        """
        if not self._config.log_errors:
            return None

        entry = {
            "event": "error",
            "timestamp": datetime.utcnow(),
            "error_type": error_type,
            "error_message": error_message,
            "context": context,
            "request_id": request_id,
        }
        result = self._col.insert_one(entry)
        logger.debug(
            "Error logged: type=%s request_id=%s context=%s",
            error_type,
            request_id,
            context,
        )
        return result.inserted_id

    # ── Operational events ───────────────────────────────────────────────────

    def write_operation_log(
        self,
        operation: str,
        status: str = "success",
        details: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
    ) -> ObjectId:
        """Log a general operational event.

        Args:
            operation: Name of the operation (e.g., ``"health_check"``, ``"deployment_validation"``).
            status: Outcome status (``"success"``, ``"failure"``, etc.).
            details: Optional metadata dict with operation-specific data.
            request_id: Optional correlation ID.

        Returns:
            ObjectId of the inserted log entry.
        """
        entry = {
            "event": "operation",
            "timestamp": datetime.utcnow(),
            "operation": operation,
            "status": status,
            "details": details or {},
            "request_id": request_id,
        }
        result = self._col.insert_one(entry)
        logger.info(
            "Operation logged: operation=%s status=%s request_id=%s",
            operation,
            status,
            request_id,
        )
        return result.inserted_id

    # ── Cost tracking ────────────────────────────────────────────────────────

    def write_cost_log(
        self,
        cost_type: str,
        cost_usd: float,
        provider: str,
        model: str,
        token_count: int,
        request_id: Optional[str] = None,
    ) -> ObjectId:
        """Log a cost event (embedding or LLM).

        Args:
            cost_type: Type of cost (``"embedding"`` or ``"llm"``).
            cost_usd: Estimated cost in USD.
            provider: Provider name (e.g., ``"voyage"``, ``"openai"``).
            model: Model name.
            token_count: Total tokens consumed.
            request_id: Optional correlation ID.

        Returns:
            ObjectId of the inserted log entry.
        """
        entry = {
            "event": "cost",
            "timestamp": datetime.utcnow(),
            "cost_type": cost_type,
            "cost_usd": cost_usd,
            "provider": provider,
            "model": model,
            "token_count": token_count,
            "request_id": request_id,
        }
        result = self._col.insert_one(entry)
        logger.debug(
            "Cost logged: type=%s provider=%s cost=$%.6f tokens=%d",
            cost_type,
            provider,
            cost_usd,
            token_count,
        )
        return result.inserted_id

    # ── Metrics logging ──────────────────────────────────────────────────────

    def write_metrics_log(
        self,
        metrics: Dict[str, Any],
        request_id: Optional[str] = None,
    ) -> ObjectId:
        """Log a metrics snapshot.

        Args:
            metrics: Dictionary of metric values (latencies, counts, etc.).
            request_id: Optional correlation ID.

        Returns:
            ObjectId of the inserted log entry.
        """
        entry = {
            "event": "metrics",
            "timestamp": datetime.utcnow(),
            "metrics": metrics,
            "request_id": request_id,
        }
        result = self._col.insert_one(entry)
        logger.debug("Metrics logged: request_id=%s", request_id)
        return result.inserted_id

    # ── Health check results ─────────────────────────────────────────────────

    def write_health_check_log(
        self,
        health_status: Dict[str, str],
        request_id: Optional[str] = None,
    ) -> ObjectId:
        """Log a health check result.

        Args:
            health_status: Dictionary with health status of each component.
            request_id: Optional correlation ID.

        Returns:
            ObjectId of the inserted log entry.
        """
        entry = {
            "event": "health_check",
            "timestamp": datetime.utcnow(),
            "health_status": health_status,
            "request_id": request_id,
        }
        result = self._col.insert_one(entry)
        logger.info("Health check logged: overall=%s", health_status.get("overall"))
        return result.inserted_id

    # ── Monitoring reports ───────────────────────────────────────────────────

    def write_monitoring_log(
        self,
        monitoring_report: Dict[str, Any],
        request_id: Optional[str] = None,
    ) -> ObjectId:
        """Log a monitoring report.

        Args:
            monitoring_report: Dictionary with connectivity and index audit results.
            request_id: Optional correlation ID.

        Returns:
            ObjectId of the inserted log entry.
        """
        entry = {
            "event": "monitoring",
            "timestamp": datetime.utcnow(),
            "report": monitoring_report,
            "request_id": request_id,
        }
        result = self._col.insert_one(entry)
        logger.info("Monitoring report logged: request_id=%s", request_id)
        return result.inserted_id

    # ── Querying ─────────────────────────────────────────────────────────────

    def get_logs_by_event(
        self, event: str, limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Retrieve recent logs of a specific event type.

        Args:
            event: Event type to filter on.
            limit: Maximum number of results to return.

        Returns:
            List of log documents, ordered newest first.
        """
        return list(
            self._col.find({"event": event})
            .sort("timestamp", -1)
            .limit(limit)
        )

    def get_logs_by_request(self, request_id: str) -> List[Dict[str, Any]]:
        """Retrieve all logs for a specific request.

        Args:
            request_id: Correlation ID to filter on.

        Returns:
            List of log documents for this request.
        """
        return list(
            self._col.find({"request_id": request_id})
            .sort("timestamp", 1)
        )

    def get_recent_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve the most recent log entries.

        Args:
            limit: Maximum number of results to return.

        Returns:
            List of log documents, ordered newest first.
        """
        return list(
            self._col.find({})
            .sort("timestamp", -1)
            .limit(limit)
        )

    def get_cost_total(self) -> float:
        """Sum all recorded costs in the logs collection.

        Returns:
            Total cost in USD across all logged events.
        """
        pipeline = [
            {"$match": {"event": "cost"}},
            {"$group": {"_id": None, "total": {"$sum": "$cost_usd"}}},
        ]
        results = list(self._col.aggregate(pipeline))
        return results[0]["total"] if results else 0.0

    def get_error_count(self) -> int:
        """Count all error log entries.

        Returns:
            Number of error events logged.
        """
        return self._col.count_documents({"event": "error"})
