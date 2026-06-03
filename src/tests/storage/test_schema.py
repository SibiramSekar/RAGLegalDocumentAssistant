"""Tests for src/storage/schema.py — document and chunk record validation."""

from __future__ import annotations

import pytest
from bson import ObjectId

from src.core.config import AppConfig
from src.ingestion.pipeline import ChunkPayload
from src.storage.schema import ChunkRecord, DocumentRecord, LogRecord


def _config(dim: int = 1024) -> AppConfig:
    cfg = AppConfig()
    cfg.embedding_dimensions = dim
    return cfg


def _payload(dim: int = 1024, text: str = "sample text") -> ChunkPayload:
    return ChunkPayload(
        text=text,
        embedding=[0.1] * dim,
        metadata={
            "source_file": "contract.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "chunk_offset": 0,
            "jurisdiction": "Federal",
            "document_type": "Contract",
            "effective_date": "2024-01-01",
            "expiration_date": None,
            "tags": ["nda"],
            "ingestion_timestamp": "2024-01-01T00:00:00+00:00",
            "embedding_model": "voyage-law-2",
            "embedding_provider": "voyage",
        },
    )


class TestDocumentRecord:
    def test_create_returns_record(self):
        rec = DocumentRecord.create(
            filename="contract.pdf",
            jurisdiction="Federal",
            document_type="Contract",
        )
        assert rec.filename == "contract.pdf"
        assert rec.status == "processing"

    def test_to_dict_has_required_keys(self):
        rec = DocumentRecord.create(
            filename="doc.pdf",
            jurisdiction="EU",
            document_type="Regulation",
        )
        d = rec.to_dict()
        assert "filename" in d
        assert "uploaded_at" in d
        assert "status" in d
        assert "global_metadata" in d

    def test_global_metadata_structure(self):
        rec = DocumentRecord.create(
            filename="doc.pdf",
            jurisdiction="EU",
            document_type="Regulation",
            effective_date="2024-06-01",
        )
        meta = rec.to_dict()["global_metadata"]
        assert meta["jurisdiction"] == "EU"
        assert meta["document_type"] == "Regulation"
        assert meta["effective_date"] == "2024-06-01"

    def test_custom_status_is_preserved(self):
        rec = DocumentRecord.create(
            filename="doc.pdf",
            jurisdiction="ALL",
            document_type="ALL",
            status="indexed",
        )
        assert rec.to_dict()["status"] == "indexed"


class TestChunkRecord:
    def test_from_chunk_payload_succeeds_with_correct_dim(self):
        cfg = _config(dim=1024)
        rec = ChunkRecord.from_chunk_payload(_payload(dim=1024), ObjectId(), cfg)
        assert rec.text_content == "sample text"

    def test_from_chunk_payload_raises_on_wrong_dim(self):
        cfg = _config(dim=1024)
        bad_payload = _payload(dim=512)
        with pytest.raises(ValueError, match="dimension mismatch"):
            ChunkRecord.from_chunk_payload(bad_payload, ObjectId(), cfg)

    def test_to_dict_contains_vector_embedding(self):
        cfg = _config(dim=1024)
        rec = ChunkRecord.from_chunk_payload(_payload(dim=1024), ObjectId(), cfg)
        d = rec.to_dict()
        assert "vector_embedding" in d
        assert len(d["vector_embedding"]) == 1024

    def test_to_dict_contains_text_content(self):
        cfg = _config(dim=1024)
        rec = ChunkRecord.from_chunk_payload(_payload(dim=1024, text="hello law"), ObjectId(), cfg)
        assert rec.to_dict()["text_content"] == "hello law"

    def test_metadata_nested_fields(self):
        cfg = _config(dim=1024)
        rec = ChunkRecord.from_chunk_payload(_payload(dim=1024), ObjectId(), cfg)
        meta = rec.to_dict()["metadata"]
        for key in ("jurisdiction", "document_type", "section_name", "page_number"):
            assert key in meta

    def test_parent_document_id_is_set(self):
        cfg = _config(dim=1024)
        parent_id = ObjectId()
        rec = ChunkRecord.from_chunk_payload(_payload(dim=1024), parent_id, cfg)
        assert rec.to_dict()["parent_document_id"] == parent_id

    def test_dimension_mismatch_message_shows_expected_and_actual(self):
        cfg = _config(dim=256)
        bad = _payload(dim=512)
        with pytest.raises(ValueError, match="256"):
            ChunkRecord.from_chunk_payload(bad, ObjectId(), cfg)

    def test_config_driven_dim_change(self):
        """Schema must adapt when embedding_dimensions changes in config."""
        for dim in (256, 512, 768, 1024):
            cfg = _config(dim=dim)
            rec = ChunkRecord.from_chunk_payload(_payload(dim=dim), ObjectId(), cfg)
            assert len(rec.to_dict()["vector_embedding"]) == dim


class TestLogRecord:
    def test_to_dict_has_event(self):
        rec = LogRecord(event="test_event", document_id=None)
        d = rec.to_dict()
        assert d["event"] == "test_event"

    def test_timestamp_is_set(self):
        rec = LogRecord(event="evt", document_id=None)
        assert rec.to_dict()["timestamp"] is not None
