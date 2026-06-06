"""Atlas Vector Search executor for the retrieval layer.

Executes the ``$vectorSearch`` aggregation pipeline against the ``chunks``
collection.  Pipeline construction is delegated to the existing
``AtlasSearchConfig`` in ``src/storage/atlas_search.py`` — this module
adds only the execution step.

``numCandidates`` is set to ``100`` as documented in
docs/retrieval/33_Context_Building.md.  This constant is defined once here
and not inlined at call sites.

Reference: docs/retrieval/30_Retrieval_Pipeline.md
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from pymongo.collection import Collection

from src.core.config import AppConfig
from src.retrieval.scorer import SearchResult
from src.storage.atlas_search import AtlasSearchConfig

logger = logging.getLogger(__name__)

_NUM_CANDIDATES = 100


class AtlasVectorSearchExecutor:
    """Executes Atlas Vector Search and returns typed ``SearchResult`` objects.

    Does not perform ranking, filtering by threshold, or context assembly —
    those responsibilities belong to ``Ranker`` and ``ContextBuilder``.
    """

    def __init__(self, collection: Collection, config: AppConfig) -> None:  # type: ignore[type-arg]
        self._collection = collection
        self._config = config

    def search(
        self,
        query_vector: List[float],
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Run the vector search and return raw candidates with scores.

        Args:
            query_vector: Embedded query produced by ``QueryEmbedder``.
            filters: Pre-filter expression from ``PrefilterBuilder``; ``None``
                means no pre-filter.

        Returns:
            Unranked list of ``SearchResult`` objects, score descending
            (Atlas returns results in score order).
        """
        pipeline = AtlasSearchConfig.get_aggregation_pipeline(
            query_vector=query_vector,
            config=self._config,
            filters=filters,
            num_candidates=_NUM_CANDIDATES,
        )

        logger.debug(
            "Executing Atlas Vector Search: index=%s top_k=%d has_filter=%s",
            self._config.vector_index_name,
            self._config.top_k,
            filters is not None,
        )

        try:
            cursor = self._collection.aggregate(pipeline)
            raw_docs: List[Dict[str, Any]] = list(cursor)
            cursor = self._collection.aggregate(pipeline)
            raw_docs = list(cursor)

            logger.info("RAW VECTOR RESULTS = %d", len(raw_docs))

            if raw_docs:
                logger.info(
                    "TOP SCORE=%s TEXT=%s",
                    raw_docs[0].get("score"),
                    raw_docs[0].get("text_content", "")[:100],
                )
        except Exception as exc:
            raise RuntimeError(
                f"Atlas Vector Search aggregation failed: {exc}"
            ) from exc

        results = [
            SearchResult(
                chunk_id=str(doc.get("_id", "")),
                text_content=doc.get("text_content", ""),
                metadata=doc.get("metadata", {}),
                score=float(doc.get("score", 0.0)),
                source="vector",
            )
            for doc in raw_docs
        ]

        logger.debug("Vector search returned %d candidates", len(results))
        return results
