"""Tests for src/storage/service.py — StorageService integration via mongomock."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import mongomock
import pytest
from bson import ObjectId

from src.core.config import AppConfig
from src.ingestion.pipeline import ChunkPayload
import src.storage.mongodb as mongo_module


def _config() -> AppConfig:
    cfg = AppConfig()
    cfg.mongodb_uri = "mongodb://localhost:27017"
    cfg.mongodb_db_name = "test_lda"
    cfg.embedding_dimensions = 1024
    cfg.documents_collection_name = "documents"
    cfg.chunks_collection_name = "chunks"
    cfg.logs_collection_name = "logs"
    cfg.vector_index_name = "vector_index"
    cfg.enable_atlas_triggers = True
    cfg.default_jurisdiction = "ALL"
    cfg.default_document_type = "ALL"
    return cfg


def _payload(chunk_index: int = 0) -> ChunkPayload:
    return ChunkPayload(
        text=f"Legal clause {chunk_index} text content here.",
        embedding=[0.0] * 1024,
        metadata={
            "source_file": "contract.pdf",
            "page_number": 0,
            "chunk_index": chunk_index,
            "chunk_offset": chunk_index * 50,
            "jurisdiction": "Federal",
            "document_type": "Contract",
            "effective_date": None,
            "expiration_date": None,
            "tags": ["nda"],
            "ingestion_timestamp": "2024-01-01T00:00:00+00:00",
            "embedding_model": "voyage-law-2",
            "embedding_provider": "voyage",
        },
    )


@pytest.fixture
def mongo_client():
    """Provide an in-memory mongomock client that replaces the real MongoClient."""
    client = mongomock.MongoClient()
    return client


@pytest.fixture
def service(mongo_client):
    """StorageService backed by an injected mongomock client."""
    from src.storage.service import StorageService
    from src.storage.collections import CollectionManager
    from src.storage.repository import ChunkRepository, DocumentRepository, LogRepository

    mongo_module._client = mongo_client
    cfg = _config()

    # Build service manually to bypass MongoDBClient.get_client()
    svc = object.__new__(StorageService)
    svc._config = cfg
    db = mongo_client[cfg.mongodb_db_name]
    svc._documents_col = db[cfg.documents_collection_name]
    svc._chunks_col = db[cfg.chunks_collection_name]
    svc._doc_repo = DocumentRepository(svc._documents_col)
    svc._chunk_repo = ChunkRepository(svc._chunks_col)
    svc._log_repo = LogRepository(db[cfg.logs_collection_name])

    yield svc

    mongo_module._client = None


class TestStorageServiceStoreDocument:
    def test_store_document_returns_object_id(self, service):
        payloads = [_payload(i) for i in range(3)]
        doc_id = service.store_document("contract.pdf", payloads)
        assert isinstance(doc_id, ObjectId)

    def test_stored_document_is_retrievable(self, service):
        doc_id = service.store_document("statute.pdf", [_payload()])
        record = service.get_document(doc_id)
        assert record is not None
        assert record["filename"] == "statute.pdf"

    def test_document_status_is_indexed_after_store(self, service):
        doc_id = service.store_document("policy.pdf", [_payload()])
        record = service.get_document(doc_id)
        assert record["status"] == "indexed"

    def test_jurisdiction_written_from_argument(self, service):
        doc_id = service.store_document(
            "doc.pdf", [_payload()], jurisdiction="EU"
        )
        record = service.get_document(doc_id)
        assert record["global_metadata"]["jurisdiction"] == "EU"

    def test_empty_payloads_creates_document(self, service):
        doc_id = service.store_document("empty.pdf", [])
        assert service.get_document(doc_id) is not None

    def test_accepts_chunk_payloads_from_ingestion_pipeline(self, service):
        """Verify ChunkPayload from ingestion pipeline is accepted without modification."""
        payloads = [_payload(i) for i in range(5)]
        doc_id = service.store_document("contract.pdf", payloads)
        assert isinstance(doc_id, ObjectId)


class TestStorageServiceDelete:
    def test_delete_removes_document(self, service):
        doc_id = service.store_document("to_delete.pdf", [_payload()])
        service.delete_document(doc_id)
        assert service.get_document(doc_id) is None

    def test_delete_removes_associated_chunks(self, service):
        payloads = [_payload(i) for i in range(3)]
        doc_id = service.store_document("chunked.pdf", payloads)
        service.delete_document(doc_id)
        assert service._chunks_col.count_documents({"parent_document_id": doc_id}) == 0


class TestStorageServiceRechunk:
    def test_rechunk_resets_status(self, service):
        doc_id = service.store_document("policy.pdf", [_payload(0), _payload(1)])
        deleted = service.rechunk(doc_id)
        assert deleted == 2
        record = service.get_document(doc_id)
        assert record["status"] == "pending_reingestion"

    def test_rechunk_deletes_chunks(self, service):
        doc_id = service.store_document("big.pdf", [_payload(i) for i in range(4)])
        service.rechunk(doc_id)
        assert service._chunks_col.count_documents({"parent_document_id": doc_id}) == 0


class TestStorageServiceHealthCheck:
    def test_health_check_returns_false_on_connection_failure(self, service):
        import pymongo.errors
        with patch(
            "src.storage.mongodb.MongoDBClient.ping",
            side_effect=pymongo.errors.ConnectionFailure("down"),
        ):
            result = service.health_check()
            assert result is False


class TestStorageServiceListDocuments:
    def test_list_documents_returns_all(self, service):
        service.store_document("a.pdf", [])
        service.store_document("b.pdf", [])
        docs = service.list_documents()
        filenames = [d["filename"] for d in docs]
        assert "a.pdf" in filenames
        assert "b.pdf" in filenames
