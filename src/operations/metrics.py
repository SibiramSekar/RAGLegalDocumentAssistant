"""Operational metrics collection for the LDA pipeline.

Tracks request counts, per-stage latencies, and error rates.  All recording
is gated on ``config.enable_metrics``.

``MetricsCollector`` is an in-memory, thread-safe store.  Subsystems call
the recording methods during pipeline execution; the operations service
reads ``get_summary()`` for reporting.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Dict, List

from src.core.config import AppConfig

logger = logging.getLogger(__name__)


@dataclass
class LatencySummary:
    """Aggregated latency statistics for a single pipeline stage."""

    stage: str
    count: int
    total_ms: float
    min_ms: float
    max_ms: float
    avg_ms: float


@dataclass
class MetricsSummary:
    """Full snapshot of current in-memory operational metrics."""

    request_count: int
    error_count: int
    error_rate: float
    embedding_latency: LatencySummary
    retrieval_latency: LatencySummary
    generation_latency: LatencySummary
    db_latency: LatencySummary
    error_breakdown: Dict[str, int] = field(default_factory=dict)


_STAGES = ("embedding", "retrieval", "generation", "db")


class MetricsCollector:
    """Thread-safe, in-memory metrics store for the LDA pipeline.

    All recording calls are no-ops when ``config.enable_metrics`` is
    ``False``, ensuring zero overhead when metrics are disabled.

    Args:
        config: Application configuration.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._request_count: int = 0
        self._error_count: int = 0
        self._latencies: Dict[str, List[float]] = {s: [] for s in _STAGES}
        self._error_breakdown: Dict[str, int] = {}

    # ── Recording ────────────────────────────────────────────────────────────

    def record_request(self) -> None:
        """Increment the global request counter by one."""
        if not self._config.enable_metrics:
            return
        with self._lock:
            self._request_count += 1

    def record_embedding_latency(self, elapsed_ms: float) -> None:
        """Record the elapsed time for an embedding API call."""
        self._record_latency("embedding", elapsed_ms)

    def record_retrieval_latency(self, elapsed_ms: float) -> None:
        """Record the elapsed time for a vector/keyword retrieval operation."""
        self._record_latency("retrieval", elapsed_ms)

    def record_generation_latency(self, elapsed_ms: float) -> None:
        """Record the elapsed time for an LLM generation call."""
        self._record_latency("generation", elapsed_ms)

    def record_db_latency(self, elapsed_ms: float) -> None:
        """Record the elapsed time for a MongoDB read/write operation."""
        self._record_latency("db", elapsed_ms)

    def record_error(self, error_type: str = "general") -> None:
        """Increment the error counter for *error_type*.

        Args:
            error_type: Short label categorising the error (e.g. ``"embedding"``,
                ``"retrieval"``, ``"generation"``).
        """
        if not self._config.enable_metrics:
            return
        with self._lock:
            self._error_count += 1
            self._error_breakdown[error_type] = (
                self._error_breakdown.get(error_type, 0) + 1
            )
        logger.debug("Error recorded: type=%s", error_type)

    # ── Reporting ────────────────────────────────────────────────────────────

    def get_summary(self) -> MetricsSummary:
        """Return an immutable snapshot of the current metrics state."""
        with self._lock:
            req = self._request_count
            err = self._error_count
            latencies = {k: list(v) for k, v in self._latencies.items()}
            breakdown = dict(self._error_breakdown)

        error_rate = err / req if req > 0 else 0.0
        return MetricsSummary(
            request_count=req,
            error_count=err,
            error_rate=error_rate,
            embedding_latency=_summarise("embedding", latencies["embedding"]),
            retrieval_latency=_summarise("retrieval", latencies["retrieval"]),
            generation_latency=_summarise("generation", latencies["generation"]),
            db_latency=_summarise("db", latencies["db"]),
            error_breakdown=breakdown,
        )

    def reset(self) -> None:
        """Reset all counters and latency records to zero."""
        with self._lock:
            self._request_count = 0
            self._error_count = 0
            self._latencies = {s: [] for s in _STAGES}
            self._error_breakdown = {}
        logger.info("Metrics collector reset")

    # ── Internal ─────────────────────────────────────────────────────────────

    def _record_latency(self, stage: str, elapsed_ms: float) -> None:
        if not self._config.enable_metrics:
            return
        with self._lock:
            self._latencies[stage].append(elapsed_ms)
        logger.debug("Latency: stage=%s elapsed_ms=%.2f", stage, elapsed_ms)


def _summarise(stage: str, values: List[float]) -> LatencySummary:
    if not values:
        return LatencySummary(
            stage=stage, count=0, total_ms=0.0, min_ms=0.0, max_ms=0.0, avg_ms=0.0
        )
    total = sum(values)
    return LatencySummary(
        stage=stage,
        count=len(values),
        total_ms=total,
        min_ms=min(values),
        max_ms=max(values),
        avg_ms=total / len(values),
    )
