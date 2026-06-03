"""MongoDB document schema definitions for the storage layer.

The schemas mirror the collection designs in docs/storage/20_MongoDB_Schema.md.
Each record class produces a plain dict that is safe to pass directly to
pymongo insert operations.

Embedding dimension is always sourced from AppConfig so the schema adapts
automatically when the provider or model changes in configuration.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from bson import ObjectId

from src.core.config import AppConfig
from src.ingestion.pipeline import ChunkPayload

logger = logging.getLogger(__name__)


@dataclass
class DocumentRecord:
    """Represents a row in the ``documents`` collection.

    Tracks the source file and its global metadata. Child chunks reference
    this record via ``parent_document_id``.
    """

    filename: str
    uploaded_at: datetime
    status: str
    jurisdiction: str
    document_type: str
    effective_date: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "uploaded_at": self.uploaded_at,
            "status": self.status,
            "global_metadata": {
                "jurisdiction": self.jurisdiction,
                "document_type": self.document_type,
                "effective_date": self.effective_date,
            },
        }

    @classmethod
    def create(
        cls,
        filename: str,
        jurisdiction: str,
        document_type: str,
        effective_date: Optional[str] = None,
        status: str = "processing",
    ) -> "DocumentRecord":
        return cls(
            filename=filename,
            uploaded_at=datetime.now(tz=timezone.utc),
            status=status,
            jurisdiction=jurisdiction,
            document_type=document_type,
            effective_date=effective_date,
        )


@dataclass
class ChunkRecord:
    """Represents a row in the ``chunks`` collection.

    The vector embedding is stored inline alongside the text content so Atlas
    Vector Search can operate directly on this collection without joins.
    """

    parent_document_id: ObjectId
    text_content: str
    vector_embedding: List[float]
    jurisdiction: str
    document_type: str
    section_name: Optional[str]
    page_number: int
    source_file: str
    chunk_index: int
    chunk_offset: int
    effective_date: Optional[str]
    expiration_date: Optional[str]
    tags: List[str]
    ingestion_timestamp: str
    embedding_model: str
    embedding_provider: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "parent_document_id": self.parent_document_id,
            "text_content": self.text_content,
            "vector_embedding": self.vector_embedding,
            "metadata": {
                "jurisdiction": self.jurisdiction,
                "document_type": self.document_type,
                "section_name": self.section_name,
                "page_number": self.page_number,
                "source_file": self.source_file,
                "chunk_index": self.chunk_index,
                "chunk_offset": self.chunk_offset,
                "effective_date": self.effective_date,
                "expiration_date": self.expiration_date,
                "tags": self.tags,
                "ingestion_timestamp": self.ingestion_timestamp,
                "embedding_model": self.embedding_model,
                "embedding_provider": self.embedding_provider,
            },
        }

    @classmethod
    def from_chunk_payload(
        cls,
        payload: ChunkPayload,
        parent_document_id: ObjectId,
        config: AppConfig,
    ) -> "ChunkRecord":
        """Build a ChunkRecord from an ingestion pipeline ChunkPayload.

        Validates that the embedding dimension matches configuration before
        constructing the record.
        """
        actual_dim = len(payload.embedding)
        expected_dim = config.embedding_dimensions
        if actual_dim != expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {expected_dim}, "
                f"got {actual_dim}. Check 'embedding_dimensions' in config.json."
            )

        meta = payload.metadata
        return cls(
            parent_document_id=parent_document_id,
            text_content=payload.text,
            vector_embedding=payload.embedding,
            jurisdiction=meta.get("jurisdiction", "ALL"),
            document_type=meta.get("document_type", "ALL"),
            section_name=meta.get("section_name"),
            page_number=int(meta.get("page_number", 0)),
            source_file=meta.get("source_file", ""),
            chunk_index=int(meta.get("chunk_index", 0)),
            chunk_offset=int(meta.get("chunk_offset", 0)),
            effective_date=meta.get("effective_date"),
            expiration_date=meta.get("expiration_date"),
            tags=list(meta.get("tags", [])),
            ingestion_timestamp=meta.get("ingestion_timestamp", ""),
            embedding_model=meta.get("embedding_model", config.embedding_model),
            embedding_provider=meta.get(
                "embedding_provider", config.embedding_provider
            ),
        )


@dataclass
class LogRecord:
    """Audit record written to the ``logs`` collection."""

    event: str
    document_id: Optional[ObjectId]
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event": self.event,
            "document_id": self.document_id,
            "details": self.details,
            "timestamp": self.timestamp,
        }
