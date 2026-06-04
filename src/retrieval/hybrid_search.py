"""Hybrid search coordinator for the retrieval layer.

Combines Atlas Vector Search with Atlas Full-Text Search (keyword) when
hybrid search is enabled via configuration.  Score fusion uses weighted
Reciprocal Rank Fusion (RRF) from ``scorer.py``.

Decision matrix (all flags sourced from ``AppConfig``):

    enable_hybrid_search=True  → vector + keyword → RRF fusion
    enable_hybrid_search=False → vector only (keyword path skipped)
    enable_vector_search=False → keyword only (fallback path)

Reference: docs/retrieval/34_Hybrid_Search.md
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from pymongo.collection import Collection

from src.core.config import AppConfig
from src.retrieval.atlas_vector_search import AtlasVectorSearchExecutor
from src.retrieval.scorer import SearchResult, reciprocal_rank_fusion

logger = logging.getLogger(__name__)

# Atlas Search index name for full-text search.
# Uses the default Atlas Search index ("default") unless overridden.
_TEXT_SEARCH_INDEX = "default"


class HybridSearchExecutor:
    """Coordinates vector and keyword search paths and fuses their results.

    The primary path is always Atlas Vector Search.  The keyword path is
    activated only when ``enable_hybrid_search`` AND
    ``enable_keyword_search`` are both ``True``.

    When ``enable_vector_search`` is ``False``, the executor falls back to
    keyword-only search (resilience path documented in
    docs/retrieval/30_Retrieval_Pipeline.md).
    """

    def __init__(self, collection: Collection, config: AppConfig) -> None:  # type: ignore[type-arg]
        self._collection = collection
        self._config = config
        self._vector_executor = AtlasVectorSearchExecutor(collection, config)

    def search(
        self,
        query_vector: Optional[List[float]],
        query_text: str,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Execute the search path dictated by configuration and return candidates.

        Args:
            query_vector: Embedded query; ``None`` triggers keyword-only fallback.
            query_text: Raw query string used for keyword search.
            filters: Atlas pre-filter expression; ``None`` means no pre-filter.

        Returns:
            Merged and scored list of ``SearchResult`` objects, best first.
        """
        use_vector = self._config.enable_vector_search and query_vector is not None
        use_keyword = (
            self._config.enable_keyword_search
            and self._config.enable_hybrid_search
        )

        vector_results: List[SearchResult] = []
        keyword_results: List[SearchResult] = []

        if use_vector:
            vector_results = self._vector_executor.search(query_vector, filters)  # type: ignore[arg-type]

        if use_keyword:
            keyword_results = self._run_keyword_search(query_text, filters)

        if use_vector and use_keyword:
            return reciprocal_rank_fusion(
                vector_results=vector_results,
                keyword_results=keyword_results,
                vector_weight=self._config.vector_weight,
                keyword_weight=self._config.keyword_weight,
            )

        if use_vector:
            return vector_results

        if use_keyword:
            return keyword_results

        logger.warning(
            "Both vector and keyword search are disabled — returning empty results."
        )
        return []

    def _run_keyword_search(
        self,
        query_text: str,
        filters: Optional[Dict[str, Any]],
    ) -> List[SearchResult]:
        """Execute an Atlas Full-Text Search ``$search`` aggregation.

        The keyword search uses the Atlas Search ``text`` operator against
        the ``text_content`` field.  The ``_TEXT_SEARCH_INDEX`` constant
        targets the default Atlas Search index created during Phase 2.

        Atlas ``$search`` does not support a pre-filter ``filter`` clause in
        the same way ``$vectorSearch`` does; metadata filtering for keyword
        results is applied as a post-``$search`` ``$match`` stage.
        """
        search_stage: Dict[str, Any] = {
            "$search": {
                "index": _TEXT_SEARCH_INDEX,
                "text": {
                    "query": query_text,
                    "path": "text_content",
                },
            }
        }

        project_stage: Dict[str, Any] = {
            "$project": {
                "text_content": 1,
                "metadata": 1,
                "score": {"$meta": "searchScore"},
            }
        }

        limit_stage: Dict[str, Any] = {"$limit": self._config.top_k}

        pipeline: List[Dict[str, Any]] = [search_stage, project_stage, limit_stage]

        if filters:
            pipeline.insert(1, {"$match": filters})

        logger.debug(
            "Executing keyword search: index=%s top_k=%d",
            _TEXT_SEARCH_INDEX,
            self._config.top_k,
        )

        try:
            cursor = self._collection.aggregate(pipeline)
            raw_docs: List[Dict[str, Any]] = list(cursor)
        except Exception as exc:
            logger.warning(
                "Keyword search failed (will use vector results only): %s", exc
            )
            return []

        results = [
            SearchResult(
                chunk_id=str(doc.get("_id", "")),
                text_content=doc.get("text_content", ""),
                metadata=doc.get("metadata", {}),
                score=float(doc.get("score", 0.0)),
                source="keyword",
            )
            for doc in raw_docs
        ]

        logger.debug("Keyword search returned %d candidates", len(results))
        return results
