"""Data access layer for the generation subsystem.

``GenerationRepository`` handles persistence concerns specific to the
generation layer.  Currently it writes generation log events to the
``logs`` MongoDB collection (same collection used by the ingestion and
storage layers).

The repository follows the same pattern as ``RetrievalRepository``:
it accepts a ``pymongo.database.Database`` instance so it can be
tested with ``mongomock`` without network access.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from pymongo.database import Database

from src.core.config import AppConfig

logger = logging.getLogger(__name__)


class GenerationRepository:
    """Persists generation log events to MongoDB.

    Args:
        db: An active MongoDB database handle.
        config: Application configuration supplying collection names.
    """

    def __init__(self, db: Database, config: AppConfig) -> None:
        self._logs = db[config.logs_collection_name]
        self._config = config

    def log_generation_event(
        self,
        query: str,
        response: str,
        provider: str,
        fallback_used: bool,
        error: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Write a generation event record to the logs collection.

        Args:
            query: The user's query.
            response: The final formatted response (or fallback text).
            provider: The LLM provider name used for this call.
            fallback_used: ``True`` when the raw-chunk fallback was triggered.
            error: Error message if the primary generation path failed.
            extra: Any additional metadata to store with the record.
        """
        if not self._config.log_responses:
            return

        record: Dict[str, Any] = {
            "event_type": "generation",
            "timestamp": datetime.now(tz=timezone.utc),
            "query": query,
            "response_length": len(response),
            "provider": provider,
            "fallback_used": fallback_used,
        }
        if error:
            record["error"] = error
        if extra:
            record.update(extra)

        try:
            self._logs.insert_one(record)
            logger.debug("Generation event logged to MongoDB.")
        except Exception as exc:
            logger.warning("Failed to log generation event: %s", exc)
