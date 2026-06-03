"""Tests for src/storage/repository.py — CRUD operations via mongomock."""

from __future__ import annotations

import pytest
import mongomock

from bson import ObjectId

from src.core.config import AppConfig
from src.ingestion.pipeline import ChunkPayload
from src.storage.repository import ChunkRepository, DocumentRepository, LogRepository


@pytest.fixture
def db():
    client = mongomock.MongoClient()
    return client["test_lda"]


@pytest.fixture
def config() -> AppConfig:
    cfg = AppConfig()
    cfg.embedding_dimensions = 1024
    cfg.embedding_provider = "voyage"
    cfg.embedding_model = "voyage-law-2"
    return cfg


@pytest.fixture
def doc_repo(db):
    return DocumentRepository(db["documents"])


@pytest.fixture
def chunk_repo(db):
    return ChunkRepository(db["chunks"])


def _payload(dim: int = 1024, chunk_index: int = 0) -> ChunkPayload:
    return ChunkPayload(
        text=f"Legal clause {chunk_index} with sufficient length for testing.",
        embedding=[0.1] * dim,
        metadata={
            "source_file": "contract.pdf",
            "page_number": 0,
            "chunk_index": chunk_index,
            "chunk_offset": chunk_index * 100,
            "jurisdiction": "Federal",
            "document_type": "Contract",
            "effective_date": None,
            "expiration_date": None,
            "tags": [],
            "ingestion_timestamp": "2024-01-01T00:00:00+00:00",
            "embedding_model": "voyage-law-2",
            "embedding_provider": "voyage",
        },
    )


class TestDocumentRepository:
    def test_save_returns_object_id(self, doc_repo):
        doc_id = doc_repo.save(
            filename="contract.pdf",
            jurisdiction="Federal",
            document_type="Contract",
        )
        assert isinstance(doc_id, ObjectId)

    def test_get_returns_inserted_record(self, doc_repo):
        doc_id = doc_repo.save(
            filename="statute.pdf",
            jurisdiction="State",
            document_type="Statute",
        )
        record = doc_repo.get(doc_id)
        assert record is not None
        assert record["filename"] == "statute.pdf"

    def test_get_returns_none_for_missing_id(self, doc_repo):
        result = doc_repo.get(ObjectId())
        assert result is None

    def test_update_status_changes_field(self, doc_repo):
        doc_id = doc_repo.save(
            filename="policy.pdf",
            jurisdiction="ALL",
            document_type="Policy",
        )
        doc_repo.update_status(doc_id, "indexed")
        record = doc_repo.get(doc_id)
        assert record["status"] == "indexed"

    def test_delete_removes_record(self, doc_repo):
        doc_id = doc_repo.save(
            filename="temp.pdf",
            jurisdiction="ALL",
            document_type="ALL",
        )
        doc_repo.delete(doc_id)
        assert doc_repo.get(doc_id) is None

    def test_list_all_returns_all_records(self, doc_repo):
        doc_repo.save("a.pdf", "ALL", "ALL")
        doc_repo.save("b.pdf", "ALL", "ALL")
        results = doc_repo.list_all()
        assert len(results) >= 2

    def test_initial_status_is_processing(self, doc_repo):
        doc_id = doc_repo.save("x.pdf", "ALL", "ALL")
        record = doc_repo.get(doc_id)
        assert record["status"] == "processing"


class TestChunkRepository:
    def test_save_many_returns_inserted_ids(self, chunk_repo, config):
        parent_id = ObjectId()
        payloads = [_payload(chunk_index=i) for i in range(3)]
        ids = chunk_repo.save_many(payloads, parent_id, config)
        assert len(ids) == 3
        assert all(isinstance(i, ObjectId) for i in ids)

    def test_save_many_empty_returns_empty(self, chunk_repo, config):
        ids = chunk_repo.save_many([], ObjectId(), config)
        assert ids == []

    def test_get_by_document_returns_correct_chunks(self, chunk_repo, config):
        parent_id = ObjectId()
        other_id = ObjectId()
        chunk_repo.save_many([_payload(chunk_index=0)], parent_id, config)
        chunk_repo.save_many([_payload(chunk_index=0)], other_id, config)
        results = chunk_repo.get_by_document(parent_id)
        assert len(results) == 1

    def test_delete_by_document_removes_only_its_chunks(self, chunk_repo, config):
        parent_id = ObjectId()
        other_id = ObjectId()
        chunk_repo.save_many([_payload(chunk_index=0), _payload(chunk_index=1)], parent_id, config)
        chunk_repo.save_many([_payload(chunk_index=0)], other_id, config)
        deleted = chunk_repo.delete_by_document(parent_id)
        assert deleted == 2
        assert len(chunk_repo.get_by_document(other_id)) == 1

    def test_saved_chunk_has_vector_embedding(self, chunk_repo, config):
        parent_id = ObjectId()
        chunk_repo.save_many([_payload()], parent_id, config)
        docs = chunk_repo.get_by_document(parent_id)
        assert "vector_embedding" in docs[0]
        assert len(docs[0]["vector_embedding"]) == 1024

    def test_saved_chunk_has_text_content(self, chunk_repo, config):
        parent_id = ObjectId()
        chunk_repo.save_many([_payload()], parent_id, config)
        docs = chunk_repo.get_by_document(parent_id)
        assert "text_content" in docs[0]
        assert docs[0]["text_content"] != ""

    def test_wrong_embedding_dim_raises(self, chunk_repo, config):
        bad_payload = ChunkPayload(
            text="some text",
            embedding=[0.0] * 512,
            metadata={
                "source_file": "x.pdf", "page_number": 0, "chunk_index": 0,
                "chunk_offset": 0, "jurisdiction": "ALL", "document_type": "ALL",
                "effective_date": None, "expiration_date": None, "tags": [],
                "ingestion_timestamp": "", "embedding_model": "", "embedding_provider": "",
            },
        )
        with pytest.raises(ValueError, match="dimension"):
            chunk_repo.save_many([bad_payload], ObjectId(), config)
