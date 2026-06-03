"""Index creation and management for the Legal Document Assistant storage layer.

Index definitions follow docs/storage/21_Vector_Indexes.md.
All methods are idempotent — they check for the index before attempting creation.
"""

from __future__ import annotations

import logging

import pymongo
from pymongo.collection import Collection
from pymongo.errors import OperationFailure

from src.core.config import AppConfig

logger = logging.getLogger(__name__)


class IndexManager:
    """Creates and validates MongoDB indexes for documents and chunks collections."""

    @staticmethod
    def ensure_vector_index(chunks_col: Collection, config: AppConfig) -> None:  # type: ignore[type-arg]
        """Create the Atlas Vector Search index on the chunks collection.

        Uses the HNSW algorithm with cosine similarity as specified in the
        vector index documentation. Filter fields for pre-filtering are added
        on jurisdiction and document_type.

        Atlas Vector Search indexes are managed separately from regular
        MongoDB indexes. On non-Atlas backends (e.g. mongomock) this call
        will raise OperationFailure, which is caught and logged as a warning.
        """
        index_name = config.vector_index_name
        definition = {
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
        }
        try:
            existing = {idx["name"] for idx in chunks_col.list_search_indexes()}
            if index_name in existing:
                logger.debug("Vector search index '%s' already exists", index_name)
                return
            chunks_col.create_search_index({"name": index_name, "definition": definition})
            logger.info(
                "Created Atlas Vector Search index '%s' (dimensions=%d)",
                index_name,
                config.embedding_dimensions,
            )
        except (OperationFailure, AttributeError, TypeError) as exc:
            logger.warning(
                "Atlas Vector Search index creation skipped "
                "(non-Atlas backend or insufficient permissions): %s",
                exc,
            )

    @staticmethod
    def ensure_metadata_indexes(chunks_col: Collection) -> None:  # type: ignore[type-arg]
        """Create supporting indexes on chunks metadata fields for pre-filtering."""
        existing_names = {
            idx["name"]
            for idx in chunks_col.index_information().values()
            if "name" in idx
        } | set(chunks_col.index_information().keys())

        compound_name = "meta_jurisdiction_doctype"
        if compound_name not in existing_names:
            chunks_col.create_index(
                [("metadata.jurisdiction", pymongo.ASCENDING),
                 ("metadata.document_type", pymongo.ASCENDING)],
                name=compound_name,
            )
            logger.info("Created compound index: %s", compound_name)
        else:
            logger.debug("Index already exists: %s", compound_name)

        parent_name = "parent_document_id_1"
        if parent_name not in existing_names:
            chunks_col.create_index(
                [("parent_document_id", pymongo.ASCENDING)],
                name=parent_name,
            )
            logger.info("Created index: parent_document_id")
        else:
            logger.debug("Index already exists: parent_document_id")

    @staticmethod
    def ensure_document_indexes(documents_col: Collection) -> None:  # type: ignore[type-arg]
        """Create supporting indexes on the documents collection."""
        existing_names = set(documents_col.index_information().keys())

        specs = [
            ("filename_1", [("filename", pymongo.ASCENDING)]),
            ("status_1", [("status", pymongo.ASCENDING)]),
            ("uploaded_at_-1", [("uploaded_at", pymongo.DESCENDING)]),
        ]
        for name, key_list in specs:
            if name not in existing_names:
                documents_col.create_index(key_list, name=name)
                logger.info("Created document index: %s", name)
            else:
                logger.debug("Index already exists: %s", name)
