"""Repository layer for the Legal Document Assistant storage layer.

Repositories encapsulate all MongoDB CRUD operations so that no other module
in the project needs to reference pymongo primitives directly.

Future retrieval and generation code interacts exclusively through these
repositories (or through StorageService which delegates to them).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from bson import ObjectId
from pymongo.collection import Collection

from src.core.config import AppConfig
from src.ingestion.pipeline import ChunkPayload
from src.storage.schema import ChunkRecord, DocumentRecord, LogRecord

logger = logging.getLogger(__name__)


class DocumentRepository:
    """CRUD operations for the ``documents`` collection."""

    def __init__(self, collection: Collection) -> None:  # type: ignore[type-arg]
        self._col = collection

    def save(
        self,
        filename: str,
        jurisdiction: str,
        document_type: str,
        effective_date: Optional[str] = None,
        status: str = "processing",
    ) -> ObjectId:
        """Insert a new document record and return its ObjectId."""
        record = DocumentRecord.create(
            filename=filename,
            jurisdiction=jurisdiction,
            document_type=document_type,
            effective_date=effective_date,
            status=status,
        )
        result = self._col.insert_one(record.to_dict())
        doc_id: ObjectId = result.inserted_id
        logger.info("Saved document record: id=%s filename=%s", doc_id, filename)
        return doc_id

    def get(self, doc_id: ObjectId) -> Optional[Dict[str, Any]]:
        """Retrieve a document record by ObjectId; returns None if not found."""
        return self._col.find_one({"_id": doc_id})

    def update_status(self, doc_id: ObjectId, status: str) -> None:
        """Update the status field of an existing document record."""
        self._col.update_one({"_id": doc_id}, {"$set": {"status": status}})
        logger.debug("Document %s status → %s", doc_id, status)

    def delete(self, doc_id: ObjectId) -> None:
        """Delete a document record by ObjectId."""
        self._col.delete_one({"_id": doc_id})
        logger.info("Deleted document record: id=%s", doc_id)

    def list_all(self) -> List[Dict[str, Any]]:
        """Return all document records."""
        return list(self._col.find({}))


class ChunkRepository:
    """CRUD operations for the ``chunks`` collection."""

    def __init__(self, collection: Collection) -> None:  # type: ignore[type-arg]
        self._col = collection

    def save_many(
        self,
        payloads: List[ChunkPayload],
        parent_document_id: ObjectId,
        config: AppConfig,
    ) -> List[ObjectId]:
        """Convert ChunkPayloads to ChunkRecords and bulk-insert them.

        Validates embedding dimensions on each payload before insertion.
        Returns a list of inserted ObjectIds in insertion order.
        """
        if not payloads:
            return []

        docs = [
            ChunkRecord.from_chunk_payload(p, parent_document_id, config).to_dict()
            for p in payloads
        ]
        result = self._col.insert_many(docs, ordered=True)
        inserted_ids: List[ObjectId] = result.inserted_ids
        logger.info(
            "Inserted %d chunks for document %s", len(inserted_ids), parent_document_id
        )
        return inserted_ids

    def get_by_document(self, doc_id: ObjectId) -> List[Dict[str, Any]]:
        """Return all chunks belonging to a given document."""
        return list(self._col.find({"parent_document_id": doc_id}))

    def delete_by_document(self, doc_id: ObjectId) -> int:
        """Delete all chunks for a document; returns the count deleted."""
        result = self._col.delete_many({"parent_document_id": doc_id})
        deleted: int = result.deleted_count
        logger.info("Deleted %d chunks for document %s", deleted, doc_id)
        return deleted


class LogRepository:
    """Write-only operations for the ``logs`` collection."""

    def __init__(self, collection: Collection) -> None:  # type: ignore[type-arg]
        self._col = collection

    def write(
        self,
        event: str,
        document_id: Optional[ObjectId] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append an audit log entry."""
        record = LogRecord(
            event=event,
            document_id=document_id,
            details=details or {},
        )
        self._col.insert_one(record.to_dict())
        logger.debug("Log written: event=%s document_id=%s", event, document_id)
