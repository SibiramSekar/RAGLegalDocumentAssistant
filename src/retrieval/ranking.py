"""Ranking and filtering of retrieval candidates.

Applies the ``similarity_threshold`` cutoff, sorts descending by score, and
caps at ``top_k``.  The reranker extension point is wired here so a future
provider can be injected via configuration without changing the interface.

Reference: docs/retrieval/32_Ranking_and_Scoring.md
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from src.core.config import AppConfig
from src.retrieval.scorer import SearchResult

logger = logging.getLogger(__name__)

# Type alias for a pluggable reranker: takes (query, results) → reordered results.
RerankerFn = Callable[[str, List[SearchResult]], List[SearchResult]]

# Registry of reranker provider factories.  Populated by future providers.
RERANKER_REGISTRY: Dict[str, Callable[[AppConfig], RerankerFn]] = {}


class Ranker:
    """Filters, sorts, and optionally reranks retrieval candidates.

    Filtering:
      - Removes any result whose score is below ``config.similarity_threshold``.
      - Validates that the threshold is in ``[0.0, 1.0]``.

    Sorting:
      - Orders surviving results by score descending.

    Capping:
      - Returns at most ``top_k`` results (caller may override via argument).

    Reranking (future):
      - When ``config.enable_reranking`` is ``True`` and the configured
        ``reranker_provider`` is present in ``RERANKER_REGISTRY``, the ranked
        list is passed through the reranker before capping.
    """

    def __init__(self, config: AppConfig) -> None:
        threshold = config.similarity_threshold
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(
                f"similarity_threshold must be in [0.0, 1.0], got {threshold}. "
                "Check 'similarity_threshold' in config.json."
            )
        self._config = config
        self._reranker: Optional[RerankerFn] = self._load_reranker()

    def rank(
        self,
        results: List[SearchResult],
        query: str = "",
        top_k: Optional[int] = None,
    ) -> List[SearchResult]:
        """Filter, sort, and cap *results*.

        Args:
            results: Raw candidates from the search executor.
            query: Original query string (passed to reranker if enabled).
            top_k: Override for the configured ``top_k``; uses config value
                when ``None``.

        Returns:
            Filtered and sorted list, length ≤ ``top_k``.
        """
        
        limit = top_k if top_k is not None else self._config.top_k
        threshold = self._config.similarity_threshold

        logger.info("Similarity threshold: %.4f", threshold)

        for i, r in enumerate(results[:10]):
            logger.info(
                "Candidate %d score=%s source=%s",
                i,
                r.score,
                getattr(r, "source", "unknown"),
            )
        
        filtered = [r for r in results if r.score >= threshold]
        logger.info("After threshold filter: %d", len(filtered))
        if len(filtered) < len(results):
            logger.debug(
                "Threshold filter (>= %.4f): %d → %d candidates",
                threshold,
                len(results),
                len(filtered),
            )

        filtered.sort(key=lambda r: r.score, reverse=True)

        if self._reranker is not None:
            logger.info("Before reranker: %d", len(filtered))
            logger.debug("Applying reranker: provider=%s", self._config.reranker_provider)
            filtered = self._reranker(query, filtered)
            logger.info("After reranker: %d", len(filtered))

        ranked = filtered[:limit]
        logger.debug("Ranked: %d results (limit=%d)", len(ranked), limit)
        return ranked

    def _load_reranker(self) -> Optional[RerankerFn]:
        """Return a reranker function if reranking is enabled and available."""
        if not self._config.enable_reranking:
            return None

        provider = self._config.reranker_provider
        if not provider:
            logger.warning(
                "enable_reranking=True but reranker_provider is not set — "
                "reranking skipped."
            )
            return None

        factory = RERANKER_REGISTRY.get(provider)
        if factory is None:
            logger.warning(
                "Reranker provider '%s' is not registered in RERANKER_REGISTRY — "
                "reranking skipped.  Add an entry to ranking.py to support it.",
                provider,
            )
            return None

        return factory(self._config)
