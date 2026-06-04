"""Query preprocessing for the retrieval layer.

Normalises the raw query string before it reaches the embedding stage.
Query rewriting (future) would also live here and is gated by
``config.enable_query_rewriting``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from src.core.config import AppConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProcessedQuery:
    """Immutable value object produced by ``QueryProcessor``."""

    text: str


class QueryProcessor:
    """Validates and normalises a raw query string.

    Currently performs whitespace stripping and non-empty validation.
    When ``config.enable_query_rewriting`` is ``True`` and a
    ``query_rewrite_model`` is configured, a rewriting step would be
    inserted here without changing the interface.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    def process(self, raw_query: str) -> ProcessedQuery:
        """Return a ``ProcessedQuery`` from a raw user query string.

        Raises:
            ValueError: If the query is empty after stripping whitespace.
        """
        cleaned = raw_query.strip()
        if not cleaned:
            raise ValueError("Query must not be empty.")

        if self._config.enable_query_rewriting:
            logger.debug(
                "Query rewriting enabled (model=%s) — not yet implemented; "
                "passing query through unchanged.",
                self._config.query_rewrite_model,
            )

        logger.debug("Processed query: %r", cleaned)
        return ProcessedQuery(text=cleaned)
