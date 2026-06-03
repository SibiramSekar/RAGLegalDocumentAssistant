"""Atlas Search configuration helpers.

Implements the $vectorSearch aggregation pipeline specification described in
docs/storage/22_Atlas_Search.md.

This module is responsible for the *configuration* side of Atlas Search:
- Returning the index definition that must be deployed to Atlas.
- Building aggregation pipeline dicts consumed by the future retrieval phase.

It does NOT execute any searches or return results.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from src.core.config import AppConfig

logger = logging.getLogger(__name__)

_DEFAULT_NUM_CANDIDATES = 100


class AtlasSearchConfig:
    """Builds Atlas Vector Search index definitions and aggregation pipelines."""

    @staticmethod
    def get_vector_search_index_definition(config: AppConfig) -> Dict[str, Any]:
        """Return the full index definition dict for the configured vector index.

        This definition matches the structure used by
        `collection.create_search_index()` and the Atlas UI / Atlas CLI.
        The ``numDimensions`` field is always sourced from
        ``config.embedding_dimensions``.
        """
        return {
            "name": config.vector_index_name,
            "definition": {
                "fields": [
                    {
                        "type": "vector",
                        "path": "vector_embedding",
                        "numDimensions": config.embedding_dimensions,
                        "similarity": "cosine",
                    },
                    {
                        "type": "filter",
                        "path": "metadata.jurisdiction",
                    },
                    {
                        "type": "filter",
                        "path": "metadata.document_type",
                    },
                ]
            },
        }

    @staticmethod
    def get_aggregation_pipeline(
        query_vector: List[float],
        config: AppConfig,
        filters: Optional[Dict[str, Any]] = None,
        num_candidates: int = _DEFAULT_NUM_CANDIDATES,
    ) -> List[Dict[str, Any]]:
        """Build a $vectorSearch aggregation pipeline.

        Constructs the pipeline exactly as documented in
        docs/storage/22_Atlas_Search.md. The retrieval phase passes this
        pipeline to ``collection.aggregate()`` without modification.

        Args:
            query_vector: The embedded query vector.
            config: Application configuration (index name, top_k, dimensions).
            filters: Optional pre-filter dict (e.g. ``{"metadata.jurisdiction": "EU"}``).
            num_candidates: HNSW candidate pool size before top-k is applied.

        Returns:
            A two-stage aggregation pipeline list: [$vectorSearch, $project].
        """
        vector_search_stage: Dict[str, Any] = {
            "$vectorSearch": {
                "index": config.vector_index_name,
                "path": "vector_embedding",
                "queryVector": query_vector,
                "numCandidates": num_candidates,
                "limit": config.top_k,
            }
        }
        if filters:
            vector_search_stage["$vectorSearch"]["filter"] = filters

        project_stage: Dict[str, Any] = {
            "$project": {
                "text_content": 1,
                "metadata": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        }
        return [vector_search_stage, project_stage]
