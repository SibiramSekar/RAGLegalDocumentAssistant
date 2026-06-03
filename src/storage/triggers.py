"""Trigger specifications and synchronisation routines.

Implements the Atlas Trigger descriptions and re-embedding support described
in docs/storage/23_Triggers_and_Sync.md.

Atlas Triggers themselves are deployed via the Atlas UI or Atlas CLI using
the JSON specifications returned by the describe_* helpers in this module.
The Python code cannot deploy triggers directly without the Atlas Admin API,
so the spec is emitted for external deployment.

The rechunking routine is a programmatic operation that runs inside this
Python process on demand.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from bson import ObjectId
from pymongo.collection import Collection

from src.core.config import AppConfig

logger = logging.getLogger(__name__)


class TriggerManager:
    """Provides Atlas Trigger specs and programmatic sync/rechunking operations."""

    @staticmethod
    def describe_index_refresher_trigger(config: AppConfig) -> Dict[str, Any]:
        """Return the Atlas Trigger JSON spec for automated index refreshes.

        The trigger fires when documents in the ``documents`` collection are
        modified, signalling that embeddings may need refreshing.

        This spec is intended for manual deployment via the Atlas UI or CLI.
        """
        return {
            "name": "lda_index_refresher",
            "type": "DATABASE",
            "config": {
                "database": config.mongodb_db_name,
                "collection": config.documents_collection_name,
                "operation_types": ["INSERT", "UPDATE", "REPLACE"],
                "full_document": True,
            },
            "function_name": "refreshIndexOnDocumentChange",
            "disabled": not config.enable_atlas_triggers,
        }

    @staticmethod
    def describe_health_sweep_trigger(config: AppConfig) -> Dict[str, Any]:
        """Return the Atlas Trigger JSON spec for scheduled health sweeps.

        The trigger validates that all chunks have the correct embedding
        dimension and non-empty text content.
        """
        return {
            "name": "lda_health_sweep",
            "type": "SCHEDULED",
            "config": {
                "schedule": "0 2 * * *",
                "skip_catchup_events": True,
            },
            "function_name": "validateChunksHealth",
            "disabled": not config.enable_atlas_triggers,
        }

    @staticmethod
    def rechunk_document(
        doc_id: ObjectId,
        documents_col: Collection,  # type: ignore[type-arg]
        chunks_col: Collection,  # type: ignore[type-arg]
    ) -> int:
        """Drop all chunks for a document and mark it as pending re-ingestion.

        The parent document record in ``documents`` is preserved so source
        tracking is not lost. The caller is responsible for triggering
        a new ingestion run against the same source file.

        Returns:
            Number of chunks deleted.
        """
        result = chunks_col.delete_many({"parent_document_id": doc_id})
        deleted_count = result.deleted_count

        documents_col.update_one(
            {"_id": doc_id},
            {"$set": {"status": "pending_reingestion"}},
        )
        logger.info(
            "Rechunk initiated for document %s: %d chunks deleted, status set to pending_reingestion",
            doc_id,
            deleted_count,
        )
        return deleted_count

    @staticmethod
    def validate_chunks_health(
        chunks_col: Collection,  # type: ignore[type-arg]
        config: AppConfig,
    ) -> List[ObjectId]:
        """Identify chunks that violate health constraints.

        Constraints checked:
        - ``vector_embedding`` exists and has exactly ``config.embedding_dimensions`` elements.
        - ``text_content`` is a non-empty string.

        Returns:
            List of ObjectIds for chunks that fail validation.
        """
        expected_dim = config.embedding_dimensions
        invalid_ids: List[ObjectId] = []

        for chunk in chunks_col.find(
            {},
            {"_id": 1, "text_content": 1, "vector_embedding": 1},
        ):
            chunk_id: ObjectId = chunk["_id"]
            text = chunk.get("text_content", "")
            embedding = chunk.get("vector_embedding", [])

            if not isinstance(text, str) or not text.strip():
                logger.warning("Chunk %s has empty or missing text_content", chunk_id)
                invalid_ids.append(chunk_id)
                continue

            if not isinstance(embedding, list) or len(embedding) != expected_dim:
                logger.warning(
                    "Chunk %s has invalid embedding: expected %d dimensions, got %d",
                    chunk_id,
                    expected_dim,
                    len(embedding) if isinstance(embedding, list) else -1,
                )
                invalid_ids.append(chunk_id)

        logger.info(
            "Health sweep complete: %d invalid chunks found out of %d total",
            len(invalid_ids),
            chunks_col.count_documents({}),
        )
        return invalid_ids
