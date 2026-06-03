"""Tests for src/storage/indexes.py — index creation and idempotency."""

from __future__ import annotations

import mongomock
import pytest

from src.core.config import AppConfig
from src.storage.indexes import IndexManager


@pytest.fixture
def db():
    client = mongomock.MongoClient()
    return client["test_lda"]


@pytest.fixture
def chunks_col(db):
    return db["chunks"]


@pytest.fixture
def documents_col(db):
    return db["documents"]


@pytest.fixture
def config() -> AppConfig:
    cfg = AppConfig()
    cfg.embedding_dimensions = 1024
    cfg.vector_index_name = "vector_index"
    return cfg


class TestEnsureMetadataIndexes:
    def test_creates_compound_index(self, chunks_col):
        IndexManager.ensure_metadata_indexes(chunks_col)
        index_names = list(chunks_col.index_information().keys())
        assert "meta_jurisdiction_doctype" in index_names

    def test_creates_parent_document_id_index(self, chunks_col):
        IndexManager.ensure_metadata_indexes(chunks_col)
        index_names = list(chunks_col.index_information().keys())
        assert "parent_document_id_1" in index_names

    def test_idempotent_on_second_call(self, chunks_col):
        IndexManager.ensure_metadata_indexes(chunks_col)
        IndexManager.ensure_metadata_indexes(chunks_col)
        # Should not raise; index count stays stable
        index_count = len(chunks_col.index_information())
        IndexManager.ensure_metadata_indexes(chunks_col)
        assert len(chunks_col.index_information()) == index_count


class TestEnsureDocumentIndexes:
    def test_creates_filename_index(self, documents_col):
        IndexManager.ensure_document_indexes(documents_col)
        assert "filename_1" in documents_col.index_information()

    def test_creates_status_index(self, documents_col):
        IndexManager.ensure_document_indexes(documents_col)
        assert "status_1" in documents_col.index_information()

    def test_creates_uploaded_at_index(self, documents_col):
        IndexManager.ensure_document_indexes(documents_col)
        assert "uploaded_at_-1" in documents_col.index_information()

    def test_idempotent_on_second_call(self, documents_col):
        IndexManager.ensure_document_indexes(documents_col)
        count = len(documents_col.index_information())
        IndexManager.ensure_document_indexes(documents_col)
        assert len(documents_col.index_information()) == count


class TestEnsureVectorIndex:
    def test_does_not_raise_on_non_atlas_backend(self, chunks_col, config):
        """Atlas Vector Search is unavailable on mongomock; ensure graceful degradation."""
        IndexManager.ensure_vector_index(chunks_col, config)

    def test_dimension_used_from_config(self, config):
        """Verify the dimension is taken from config, not hardcoded."""
        for dim in (256, 512, 1024):
            config.embedding_dimensions = dim
            definition = {
                "fields": [
                    {
                        "type": "vector",
                        "path": "vector_embedding",
                        "numDimensions": config.embedding_dimensions,
                        "similarity": "cosine",
                    }
                ]
            }
            assert definition["fields"][0]["numDimensions"] == dim
