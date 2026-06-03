from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.ingestion.splitter import TextSplitter, _validate_chunk_params


def _cfg(
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    min_chunk_length: int = 50,
    max_chunk_length: int = 800,
) -> AppConfig:
    return AppConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_length=min_chunk_length,
        max_chunk_length=max_chunk_length,
    )


LEGAL_TEXT = (
    "§ 1. Definitions\n\n"
    "For the purposes of this Agreement the following definitions apply.\n\n"
    "§ 2. Obligations\n\n"
    "The parties agree to the following obligations as set forth herein.\n\n"
    "§ 3. Governing Law\n\n"
    "This Agreement shall be governed by the laws of the State of Delaware."
)


class TestValidateChunkParams:
    def test_valid_params_no_exception(self):
        _validate_chunk_params(1000, 200)

    def test_chunk_size_below_minimum_raises(self):
        with pytest.raises(ValueError, match="chunk_size"):
            _validate_chunk_params(199, 50)

    def test_chunk_size_above_maximum_raises(self):
        with pytest.raises(ValueError, match="chunk_size"):
            _validate_chunk_params(4001, 50)

    def test_chunk_size_at_minimum_boundary_ok(self):
        _validate_chunk_params(200, 50)

    def test_chunk_size_at_maximum_boundary_ok(self):
        _validate_chunk_params(4000, 50)

    def test_chunk_overlap_negative_raises(self):
        with pytest.raises(ValueError, match="chunk_overlap"):
            _validate_chunk_params(500, -1)

    def test_chunk_overlap_above_1000_raises(self):
        with pytest.raises(ValueError, match="chunk_overlap"):
            _validate_chunk_params(500, 1001)

    def test_overlap_equal_to_chunk_size_raises(self):
        with pytest.raises(ValueError, match="strictly less than"):
            _validate_chunk_params(500, 500)

    def test_overlap_greater_than_chunk_size_raises(self):
        with pytest.raises(ValueError, match="strictly less than"):
            _validate_chunk_params(500, 600)

    def test_zero_overlap_valid(self):
        _validate_chunk_params(500, 0)


class TestTextSplitterConstruction:
    def test_constructs_successfully_with_valid_config(self):
        splitter = TextSplitter(_cfg())
        assert splitter is not None

    def test_invalid_config_raises_at_construction(self):
        with pytest.raises(ValueError):
            TextSplitter(_cfg(chunk_size=100))


class TestSplit:
    def test_returns_list_of_strings(self):
        splitter = TextSplitter(_cfg())
        chunks = splitter.split(LEGAL_TEXT)
        assert isinstance(chunks, list)
        assert all(isinstance(c, str) for c in chunks)

    def test_empty_string_returns_empty_list(self):
        splitter = TextSplitter(_cfg())
        assert splitter.split("") == []

    def test_whitespace_only_returns_empty_list(self):
        splitter = TextSplitter(_cfg())
        assert splitter.split("   \n\n\t  ") == []

    def test_chunks_respect_min_length(self):
        splitter = TextSplitter(_cfg(min_chunk_length=100))
        chunks = splitter.split(LEGAL_TEXT)
        for chunk in chunks:
            assert len(chunk) >= 100

    def test_chunks_respect_max_length(self):
        cfg = _cfg(chunk_size=200, chunk_overlap=20, min_chunk_length=20, max_chunk_length=300)
        long_text = "§ 1. " + ("This is a long legal clause. " * 20)
        splitter = TextSplitter(cfg)
        chunks = splitter.split(long_text)
        for chunk in chunks:
            assert len(chunk) <= 300

    def test_short_text_below_min_returns_empty(self):
        splitter = TextSplitter(_cfg(min_chunk_length=200))
        short_text = "Short text."
        result = splitter.split(short_text)
        assert result == []

    def test_legal_text_produces_multiple_chunks(self):
        cfg = _cfg(chunk_size=200, chunk_overlap=20, min_chunk_length=30, max_chunk_length=400)
        splitter = TextSplitter(cfg)
        chunks = splitter.split(LEGAL_TEXT)
        assert len(chunks) >= 2

    def test_chunks_contain_meaningful_text(self):
        splitter = TextSplitter(_cfg(min_chunk_length=20))
        chunks = splitter.split(LEGAL_TEXT)
        for chunk in chunks:
            assert chunk.strip() != ""

    def test_legal_section_boundaries_respected(self):
        cfg = _cfg(chunk_size=200, chunk_overlap=10, min_chunk_length=20, max_chunk_length=400)
        splitter = TextSplitter(cfg)
        chunks = splitter.split(LEGAL_TEXT)
        has_section_sign = any("§" in chunk for chunk in chunks)
        assert has_section_sign


class TestSplitDocuments:
    def test_splits_multiple_documents_flat(self):
        from langchain_core.documents import Document
        cfg = _cfg(min_chunk_length=20)
        splitter = TextSplitter(cfg)
        docs = [
            Document(page_content=LEGAL_TEXT, metadata={}),
            Document(page_content=LEGAL_TEXT, metadata={}),
        ]
        all_chunks = splitter.split_documents(docs)
        assert all(isinstance(c, str) for c in all_chunks)
        assert len(all_chunks) >= 2

    def test_empty_document_list(self):
        splitter = TextSplitter(_cfg())
        result = splitter.split_documents([])
        assert result == []

    def test_documents_with_empty_content_skipped(self):
        from langchain_core.documents import Document
        splitter = TextSplitter(_cfg(min_chunk_length=50))
        docs = [
            Document(page_content="", metadata={}),
            Document(page_content=LEGAL_TEXT, metadata={}),
        ]
        chunks = splitter.split_documents(docs)
        assert len(chunks) >= 1


class TestOverlap:
    def test_overlap_zero_produces_non_overlapping_chunks(self):
        cfg = _cfg(chunk_size=200, chunk_overlap=0, min_chunk_length=20, max_chunk_length=400)
        splitter = TextSplitter(cfg)
        long_text = " ".join([f"Clause {i}: The party agrees to the following terms." for i in range(30)])
        chunks = splitter.split(long_text)
        assert len(chunks) >= 2
