from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.core.config import AppConfig
from src.ingestion.metadata import ChunkMetadata, MetadataBuilder

SAMPLE_CHUNKS = [
    "§ 1. Definitions — For the purposes of this Agreement the following apply.",
    "§ 2. Obligations — The parties agree to the following terms and conditions.",
    "§ 3. Governing Law — This Agreement is governed by Delaware law.",
]

SAMPLE_SOURCE_META = {
    "source": "/docs/contract.pdf",
    "page": 2,
}


@pytest.fixture
def builder() -> MetadataBuilder:
    return MetadataBuilder(AppConfig())


class TestChunkMetadataSchema:
    def test_all_required_fields_present(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS, SAMPLE_SOURCE_META)
        m = meta_list[0]
        required = [
            "source_file", "page_number", "chunk_index", "chunk_offset",
            "jurisdiction", "document_type", "effective_date", "expiration_date",
            "tags", "ingestion_timestamp", "embedding_model", "embedding_provider",
        ]
        d = m.to_dict()
        for field_name in required:
            assert field_name in d

    def test_to_dict_returns_dict(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        assert isinstance(meta_list[0].to_dict(), dict)

    def test_chunk_index_sequential_from_zero(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS, SAMPLE_SOURCE_META)
        for expected_idx, meta in enumerate(meta_list):
            assert meta.chunk_index == expected_idx

    def test_source_file_populated(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        assert meta_list[0].source_file == "/docs/contract.pdf"

    def test_page_number_populated(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        assert meta_list[0].page_number == 2

    def test_embedding_model_from_config(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        assert meta_list[0].embedding_model == AppConfig().embedding_model

    def test_embedding_provider_from_config(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        assert meta_list[0].embedding_provider == AppConfig().embedding_provider


class TestDefaults:
    def test_default_jurisdiction_from_config(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        assert meta_list[0].jurisdiction == AppConfig().default_jurisdiction

    def test_default_document_type_from_config(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        assert meta_list[0].document_type == AppConfig().default_document_type

    def test_effective_date_defaults_to_none(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        assert meta_list[0].effective_date is None

    def test_expiration_date_defaults_to_none(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        assert meta_list[0].expiration_date is None

    def test_tags_defaults_to_empty_list(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        assert meta_list[0].tags == []

    def test_source_defaults_to_unknown_when_missing(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], {})
        assert meta_list[0].source_file == "unknown"

    def test_page_defaults_to_zero_when_missing(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], {})
        assert meta_list[0].page_number == 0


class TestCallerSuppliedValues:
    def test_jurisdiction_override(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META, jurisdiction="EU")
        assert meta_list[0].jurisdiction == "EU"

    def test_document_type_override(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META, document_type="Statute")
        assert meta_list[0].document_type == "Statute"

    def test_effective_date_passed_through(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META, effective_date="2024-01-01")
        assert meta_list[0].effective_date == "2024-01-01"

    def test_expiration_date_passed_through(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META, expiration_date="2026-12-31")
        assert meta_list[0].expiration_date == "2026-12-31"

    def test_tags_passed_through(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META, tags=["employment", "confidential"])
        assert "employment" in meta_list[0].tags
        assert "confidential" in meta_list[0].tags

    def test_tags_are_copied_not_shared(self, builder):
        original_tags = ["tag1"]
        meta_list = builder.build(SAMPLE_CHUNKS, SAMPLE_SOURCE_META, tags=original_tags)
        meta_list[0].tags.append("extra")
        assert "extra" not in meta_list[1].tags


class TestIngestionTimestamp:
    def test_ingestion_timestamp_is_string(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        assert isinstance(meta_list[0].ingestion_timestamp, str)

    def test_ingestion_timestamp_is_valid_iso8601(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        ts = meta_list[0].ingestion_timestamp
        parsed = datetime.fromisoformat(ts)
        assert parsed is not None

    def test_ingestion_timestamp_is_utc(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        ts = meta_list[0].ingestion_timestamp
        parsed = datetime.fromisoformat(ts)
        assert parsed.utcoffset() is not None
        assert parsed.utcoffset().total_seconds() == 0

    def test_all_chunks_in_batch_share_same_timestamp(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS, SAMPLE_SOURCE_META)
        timestamps = {m.ingestion_timestamp for m in meta_list}
        assert len(timestamps) == 1


class TestLLMEnrichment:
    def test_enrich_with_llm_noop_when_llm_is_none(self, builder):
        meta_list = builder.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        result = builder.enrich_with_llm(SAMPLE_CHUNKS[:1], meta_list)
        assert result is meta_list

    def test_builder_with_no_llm_still_builds_metadata(self):
        builder_no_llm = MetadataBuilder(AppConfig(), llm=None)
        meta_list = builder_no_llm.build(SAMPLE_CHUNKS[:1], SAMPLE_SOURCE_META)
        assert len(meta_list) == 1
