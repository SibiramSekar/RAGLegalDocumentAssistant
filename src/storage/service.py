"""StorageService — primary entry point for the storage subsystem.

Orchestrates connection management, collection initialisation, index creation,
and all document/chunk lifecycle operations. Future retrieval and generation
phases import and use StorageService; they do not interact with lower-level
modules directly.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import pymongo.errors
from bson import ObjectId

from src.core.config import AppConfig
from src.ingestion.pipeline import ChunkPayload
from src.storage.collections import CollectionManager
from src.storage.indexes import IndexManager
from src.storage.mongodb import MongoDBClient
from src.storage.repository import ChunkRepository, DocumentRepository, LogRepository
from src.storage.triggers import TriggerManager

logger = logging.getLogger(__name__)


class StorageService:
    """Coordinates all storage layer operations for the LDA system.

    Instantiate once at application startup via ``StorageService(config)``
    and share the instance across the process.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        db = MongoDBClient.get_database(config)

        documents_col = CollectionManager.get_documents_collection(db, config)
        chunks_col = CollectionManager.get_chunks_collection(db, config)
        logs_col = CollectionManager.get_logs_collection(db, config)

        self._doc_repo = DocumentRepository(documents_col)
        self._chunk_repo = ChunkRepository(chunks_col)
        self._log_repo = LogRepository(logs_col)
        self._documents_col = documents_col
        self._chunks_col = chunks_col

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def initialise(self) -> None:
        """Create collections and indexes; idempotent — safe to call at every startup."""
        db = MongoDBClient.get_database(self._config)
        CollectionManager.initialise_all(db, self._config)
        IndexManager.ensure_document_indexes(self._documents_col)
        IndexManager.ensure_metadata_indexes(self._chunks_col)
        IndexManager.ensure_vector_index(self._chunks_col, self._config)
        logger.info("Storage layer initialised successfully")

    def health_check(self) -> bool:
        """Return True if the MongoDB connection is healthy."""
        try:
            MongoDBClient.ping(self._config)
            return True
        except pymongo.errors.ConnectionFailure:
            logger.error("Storage health check failed")
            return False

    # ── Document lifecycle ───────────────────────────────────────────────────

    def store_document(
        self,
        filename: str,
        payloads: List[ChunkPayload],
        jurisdiction: Optional[str] = None,
        document_type: Optional[str] = None,
        effective_date: Optional[str] = None,
    ) -> ObjectId:
        """Persist a complete ingestion result (document + chunks) to MongoDB.

        Workflow:
        1. Insert a document record (status=``processing``).
        2. Bulk-insert all chunk records linked to the document.
        3. Update document status to ``indexed``.
        4. Write an audit log entry.

        Args:
            filename: Source file name (basename recommended).
            payloads: Output of ``IngestionPipeline.run()``.
            jurisdiction: Overrides default if provided.
            document_type: Overrides default if provided.
            effective_date: ISO-8601 date string or None.

        Returns:
            The ObjectId of the newly created document record.
        """
        resolved_jurisdiction = jurisdiction or self._config.default_jurisdiction
        resolved_doc_type = document_type or self._config.default_document_type

        doc_id = self._doc_repo.save(
            filename=filename,
            jurisdiction=resolved_jurisdiction,
            document_type=resolved_doc_type,
            effective_date=effective_date,
            status="processing",
        )

        try:
            self._chunk_repo.save_many(payloads, doc_id, self._config)
        except Exception:
            self._doc_repo.update_status(doc_id, "failed")
            self._log_repo.write(
                event="store_document_failed",
                document_id=doc_id,
                details={"filename": filename, "chunk_count": len(payloads)},
            )
            raise

        self._doc_repo.update_status(doc_id, "indexed")
        self._log_repo.write(
            event="store_document_success",
            document_id=doc_id,
            details={
                "filename": filename,
                "chunk_count": len(payloads),
                "jurisdiction": resolved_jurisdiction,
                "document_type": resolved_doc_type,
            },
        )
        logger.info(
            "Document stored successfully: id=%s filename=%s chunks=%d",
            doc_id,
            filename,
            len(payloads),
        )
        return doc_id

    def get_document(self, doc_id: ObjectId) -> Optional[Dict[str, Any]]:
        """Retrieve a document record by ObjectId."""
        return self._doc_repo.get(doc_id)

    def delete_document(self, doc_id: ObjectId) -> None:
        """Delete a document record and all its associated chunks."""
        self._chunk_repo.delete_by_document(doc_id)
        self._doc_repo.delete(doc_id)
        self._log_repo.write(
            event="delete_document",
            document_id=doc_id,
        )
        logger.info("Document and all chunks deleted: id=%s", doc_id)

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return all document records."""
        return self._doc_repo.list_all()

    # ── Synchronisation ──────────────────────────────────────────────────────

    def rechunk(self, doc_id: ObjectId) -> int:
        """Drop chunks for a document and flag it for re-ingestion.

        The source document record is preserved. Returns the number of chunks
        deleted. The caller must re-run the ingestion pipeline and call
        ``store_document`` again to repopulate the chunks.
        """
        deleted = TriggerManager.rechunk_document(
            doc_id, self._documents_col, self._chunks_col
        )
        self._log_repo.write(
            event="rechunk_initiated",
            document_id=doc_id,
            details={"chunks_deleted": deleted},
        )
        return deleted

    def validate_health(self) -> List[ObjectId]:
        """Run a health sweep over all chunks; returns ids of invalid chunks."""
        return TriggerManager.validate_chunks_health(self._chunks_col, self._config)
