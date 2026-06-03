"""Tests for src/storage/triggers.py — trigger specs and sync operations."""

from __future__ import annotations

import mongomock
import pytest
from bson import ObjectId

from src.core.config import AppConfig
from src.ingestion.pipeline import ChunkPayload
from src.storage.triggers import TriggerManager


@pytest.fixture
def db():
    client = mongomock.MongoClient()
    return client["test_lda"]


@pytest.fixture
def documents_col(db):
    return db["documents"]


@pytest.fixture
def chunks_col(db):
    return db["chunks"]


@pytest.fixture
def config() -> AppConfig:
    cfg = AppConfig()
    cfg.mongodb_db_name = "test_lda"
    cfg.documents_collection_name = "documents"
    cfg.chunks_collection_name = "chunks"
    cfg.embedding_dimensions = 1024
    cfg.enable_atlas_triggers = True
    return cfg


def _insert_document(documents_col, doc_id: ObjectId) -> None:
    documents_col.insert_one({
        "_id": doc_id,
        "filename": "test.pdf",
        "status": "indexed",
        "global_metadata": {},
    })


def _insert_chunks(chunks_col, parent_id: ObjectId, count: int = 3) -> None:
    docs = [
        {
            "parent_document_id": parent_id,
            "text_content": f"Chunk {i} text.",
            "vector_embedding": [0.1] * 1024,
            "metadata": {
                "jurisdiction": "ALL",
                "document_type": "ALL",
                "page_number": 0,
                "section_name": None,
            },
        }
        for i in range(count)
    ]
    chunks_col.insert_many(docs)


class TestDescribeTriggerSpecs:
    def test_index_refresher_spec_has_name(self, config):
        spec = TriggerManager.describe_index_refresher_trigger(config)
        assert "name" in spec
        assert "lda" in spec["name"]

    def test_index_refresher_spec_references_documents_collection(self, config):
        spec = TriggerManager.describe_index_refresher_trigger(config)
        assert spec["config"]["collection"] == config.documents_collection_name

    def test_health_sweep_spec_has_name(self, config):
        spec = TriggerManager.describe_health_sweep_trigger(config)
        assert "name" in spec

    def test_health_sweep_spec_is_scheduled(self, config):
        spec = TriggerManager.describe_health_sweep_trigger(config)
        assert spec["type"] == "SCHEDULED"

    def test_trigger_disabled_when_config_disabled(self, config):
        config.enable_atlas_triggers = False
        spec = TriggerManager.describe_index_refresher_trigger(config)
        assert spec["disabled"] is True

    def test_trigger_enabled_when_config_enabled(self, config):
        config.enable_atlas_triggers = True
        spec = TriggerManager.describe_index_refresher_trigger(config)
        assert spec["disabled"] is False


class TestRechunkDocument:
    def test_rechunk_deletes_all_chunks(self, documents_col, chunks_col):
        doc_id = ObjectId()
        _insert_document(documents_col, doc_id)
        _insert_chunks(chunks_col, doc_id, count=4)
        deleted = TriggerManager.rechunk_document(doc_id, documents_col, chunks_col)
        assert deleted == 4
        assert chunks_col.count_documents({"parent_document_id": doc_id}) == 0

    def test_rechunk_sets_pending_reingestion_status(self, documents_col, chunks_col):
        doc_id = ObjectId()
        _insert_document(documents_col, doc_id)
        _insert_chunks(chunks_col, doc_id, count=2)
        TriggerManager.rechunk_document(doc_id, documents_col, chunks_col)
        record = documents_col.find_one({"_id": doc_id})
        assert record["status"] == "pending_reingestion"

    def test_rechunk_preserves_document_record(self, documents_col, chunks_col):
        doc_id = ObjectId()
        _insert_document(documents_col, doc_id)
        _insert_chunks(chunks_col, doc_id, count=1)
        TriggerManager.rechunk_document(doc_id, documents_col, chunks_col)
        assert documents_col.find_one({"_id": doc_id}) is not None

    def test_rechunk_does_not_affect_other_documents(self, documents_col, chunks_col):
        doc_id_a = ObjectId()
        doc_id_b = ObjectId()
        _insert_document(documents_col, doc_id_a)
        _insert_document(documents_col, doc_id_b)
        _insert_chunks(chunks_col, doc_id_a, count=2)
        _insert_chunks(chunks_col, doc_id_b, count=3)
        TriggerManager.rechunk_document(doc_id_a, documents_col, chunks_col)
        assert chunks_col.count_documents({"parent_document_id": doc_id_b}) == 3


class TestValidateChunksHealth:
    def test_returns_empty_for_all_valid_chunks(self, chunks_col, config):
        parent_id = ObjectId()
        _insert_chunks(chunks_col, parent_id, count=3)
        invalid = TriggerManager.validate_chunks_health(chunks_col, config)
        assert invalid == []

    def test_flags_chunk_with_wrong_embedding_dim(self, chunks_col, config):
        parent_id = ObjectId()
        chunks_col.insert_one({
            "parent_document_id": parent_id,
            "text_content": "Some valid text.",
            "vector_embedding": [0.1] * 512,  # wrong: config expects 1024
            "metadata": {},
        })
        invalid = TriggerManager.validate_chunks_health(chunks_col, config)
        assert len(invalid) == 1

    def test_flags_chunk_with_empty_text(self, chunks_col, config):
        parent_id = ObjectId()
        chunks_col.insert_one({
            "parent_document_id": parent_id,
            "text_content": "   ",
            "vector_embedding": [0.1] * 1024,
            "metadata": {},
        })
        invalid = TriggerManager.validate_chunks_health(chunks_col, config)
        assert len(invalid) == 1

    def test_valid_chunks_not_included_in_results(self, chunks_col, config):
        parent_id = ObjectId()
        _insert_chunks(chunks_col, parent_id, count=5)
        chunks_col.insert_one({
            "parent_document_id": parent_id,
            "text_content": "",
            "vector_embedding": [0.1] * 1024,
            "metadata": {},
        })
        invalid = TriggerManager.validate_chunks_health(chunks_col, config)
        assert len(invalid) == 1
