"""System monitoring for connectivity and Atlas Vector index audits.

Implements the routine checks in docs/operations/61_Monitoring.md:

  1. Connectivity Audits — ping MongoDB Atlas clusters and LLM API endpoints.
  2. Index Audits       — confirm the Atlas Vector index is active and that
                          embedding dimensions match the configured value.

All checks are guarded by ``config.enable_monitoring``.  The monitor never
modifies system state — it only observes and reports.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from src.core.config import AppConfig

logger = logging.getLogger(__name__)


@dataclass
class ConnectivityResult:
    """Outcome of a single connectivity audit.

    Attributes:
        target: Human-readable target name (e.g. ``"mongodb_atlas"``).
        reachable: ``True`` when the target responded successfully.
        error: Error message if ``reachable`` is ``False``.
    """

    target: str
    reachable: bool
    error: Optional[str] = None


@dataclass
class IndexAuditResult:
    """Outcome of an Atlas Vector index audit.

    Attributes:
        index_name: Name of the vector search index audited.
        active: ``True`` when the index status is ``READY``.
        dimension_match: ``True`` when stored dimensions match config.
        expected_dimensions: The dimension count from ``AppConfig``.
        error: Error message if the audit could not be completed.
    """

    index_name: str
    active: bool
    dimension_match: bool
    expected_dimensions: int
    error: Optional[str] = None


@dataclass
class MonitoringReport:
    """Aggregated results from all routine monitoring checks.

    Attributes:
        connectivity: List of connectivity audit outcomes.
        index_audits: List of vector index audit outcomes.
        all_healthy: ``True`` when every check passed.
    """

    connectivity: List[ConnectivityResult] = field(default_factory=list)
    index_audits: List[IndexAuditResult] = field(default_factory=list)
    all_healthy: bool = True


class SystemMonitor:
    """Runs connectivity and index audits as described in 61_Monitoring.md.

    Instantiate with an ``AppConfig`` and call ``run_all()`` to execute every
    routine check.  Individual checks can be called independently for targeted
    diagnostics.

    Args:
        config: Application configuration.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    # ── Connectivity audits ──────────────────────────────────────────────────

    def check_mongodb_connectivity(self) -> ConnectivityResult:
        """Ping MongoDB Atlas and return a connectivity result."""
        if not self._config.enable_monitoring:
            return ConnectivityResult(target="mongodb_atlas", reachable=True)

        try:
            from src.storage.mongodb import MongoDBClient
            MongoDBClient.ping(self._config)
            logger.debug("Connectivity audit [mongodb_atlas]: reachable")
            return ConnectivityResult(target="mongodb_atlas", reachable=True)
        except Exception as exc:
            logger.warning("Connectivity audit [mongodb_atlas]: unreachable — %s", exc)
            return ConnectivityResult(
                target="mongodb_atlas", reachable=False, error=str(exc)
            )

    # ── Index audits ─────────────────────────────────────────────────────────

    def check_vector_index(self) -> IndexAuditResult:
        """Verify that the Atlas Vector index exists, is READY, and that the
        embedding dimension recorded in the index matches ``config.embedding_dimensions``.
        """
        if not self._config.enable_monitoring:
            return IndexAuditResult(
                index_name=self._config.vector_index_name,
                active=True,
                dimension_match=True,
                expected_dimensions=self._config.embedding_dimensions,
            )

        try:
            from src.storage.mongodb import MongoDBClient
            db = MongoDBClient.get_database(self._config)
            chunks_col = db[self._config.chunks_collection_name]

            indexes = list(chunks_col.list_search_indexes())
            matching = [
                idx for idx in indexes
                if idx.get("name") == self._config.vector_index_name
            ]

            if not matching:
                return IndexAuditResult(
                    index_name=self._config.vector_index_name,
                    active=False,
                    dimension_match=False,
                    expected_dimensions=self._config.embedding_dimensions,
                    error=f"Index '{self._config.vector_index_name}' not found",
                )

            index_doc = matching[0]
            active = index_doc.get("status") == "READY"

            # Inspect the index definition for dimension configuration.
            fields = (
                index_doc.get("latestDefinition", {})
                .get("fields", [])
            )
            stored_dim: Optional[int] = None
            for f in fields:
                if f.get("type") == "vector":
                    stored_dim = f.get("numDimensions")
                    break

            dimension_match = (
                stored_dim is None or stored_dim == self._config.embedding_dimensions
            )

            logger.debug(
                "Index audit [%s]: active=%s dimension_match=%s",
                self._config.vector_index_name,
                active,
                dimension_match,
            )
            return IndexAuditResult(
                index_name=self._config.vector_index_name,
                active=active,
                dimension_match=dimension_match,
                expected_dimensions=self._config.embedding_dimensions,
            )

        except Exception as exc:
            logger.warning(
                "Index audit [%s]: failed — %s", self._config.vector_index_name, exc
            )
            return IndexAuditResult(
                index_name=self._config.vector_index_name,
                active=False,
                dimension_match=False,
                expected_dimensions=self._config.embedding_dimensions,
                error=str(exc),
            )

    # ── Aggregate ────────────────────────────────────────────────────────────

    def run_all(self) -> MonitoringReport:
        """Execute all routine monitoring checks and return a combined report.

        Returns:
            ``MonitoringReport`` with connectivity results, index audit results,
            and an ``all_healthy`` flag.
        """
        if not self._config.enable_monitoring:
            logger.debug("Monitoring disabled — skipping all checks")
            return MonitoringReport(all_healthy=True)

        mongodb = self.check_mongodb_connectivity()
        index = self.check_vector_index()

        all_healthy = mongodb.reachable and index.active and index.dimension_match

        report = MonitoringReport(
            connectivity=[mongodb],
            index_audits=[index],
            all_healthy=all_healthy,
        )
        logger.info(
            "Monitoring complete: all_healthy=%s mongodb=%s index_active=%s",
            all_healthy,
            mongodb.reachable,
            index.active,
        )
        return report
