"""Tests for src/retrieval/atlas_vector_search.py"""

from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

from src.core.config import AppConfig
from src.retrieval.atlas_vector_search import AtlasVectorSearchExecutor
from src.retrieval.scorer import SearchResult


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "vector_index_name": "vector_index",
        "top_k": 5,
        "embedding_dimensions": 1024,
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


def _mock_collection(docs: List[Dict[str, Any]]) -> MagicMock:
    col = MagicMock()
    col.aggregate.return_value = iter(docs)
    return col


def _sample_doc(chunk_id: str = "abc123", score: float = 0.85) -> Dict[str, Any]:
    from bson import ObjectId
    return {
        "_id": ObjectId(),
        "text_content": "Sample legal text.",
        "metadata": {
            "jurisdiction": "EU",
            "document_type": "Contract",
            "source_file": "contract.pdf",
            "section_name": "Section 3",
            "page_number": 5,
            "chunk_index": 2,
        },
        "score": score,
    }


class TestAtlasVectorSearchExecutorSearch:
    def test_returns_list_of_search_results(self):
        col = _mock_collection([_sample_doc()])
        executor = AtlasVectorSearchExecutor(col, _cfg())
        results = executor.search([0.1] * 1024)
        assert isinstance(results, list)
        assert all(isinstance(r, SearchResult) for r in results)

    def test_score_extracted_correctly(self):
        col = _mock_collection([_sample_doc(score=0.92)])
        executor = AtlasVectorSearchExecutor(col, _cfg())
        results = executor.search([0.1] * 1024)
        assert results[0].score == pytest.approx(0.92)

    def test_text_content_extracted(self):
        col = _mock_collection([_sample_doc()])
        executor = AtlasVectorSearchExecutor(col, _cfg())
        results = executor.search([0.1] * 1024)
        assert results[0].text_content == "Sample legal text."

    def test_source_is_vector(self):
        col = _mock_collection([_sample_doc()])
        executor = AtlasVectorSearchExecutor(col, _cfg())
        results = executor.search([0.1] * 1024)
        assert results[0].source == "vector"

    def test_metadata_extracted(self):
        col = _mock_collection([_sample_doc()])
        executor = AtlasVectorSearchExecutor(col, _cfg())
        results = executor.search([0.1] * 1024)
        assert results[0].metadata["jurisdiction"] == "EU"

    def test_empty_collection_returns_empty_list(self):
        col = _mock_collection([])
        executor = AtlasVectorSearchExecutor(col, _cfg())
        results = executor.search([0.1] * 1024)
        assert results == []

    def test_multiple_docs_returned(self):
        docs = [_sample_doc(score=0.9), _sample_doc(score=0.7), _sample_doc(score=0.5)]
        col = _mock_collection(docs)
        executor = AtlasVectorSearchExecutor(col, _cfg())
        results = executor.search([0.1] * 1024)
        assert len(results) == 3

    def test_aggregate_called_with_pipeline(self):
        col = _mock_collection([])
        executor = AtlasVectorSearchExecutor(col, _cfg())
        executor.search([0.1] * 1024)
        col.aggregate.assert_called_once()
        pipeline = col.aggregate.call_args[0][0]
        assert any("$vectorSearch" in stage for stage in pipeline)

    def test_filters_passed_to_pipeline(self):
        col = _mock_collection([])
        executor = AtlasVectorSearchExecutor(col, _cfg())
        filters = {"metadata.jurisdiction": "EU"}
        executor.search([0.1] * 1024, filters=filters)
        pipeline = col.aggregate.call_args[0][0]
        vs_stage = next(s for s in pipeline if "$vectorSearch" in s)
        assert vs_stage["$vectorSearch"]["filter"] == filters

    def test_no_filter_key_when_filters_none(self):
        col = _mock_collection([])
        executor = AtlasVectorSearchExecutor(col, _cfg())
        executor.search([0.1] * 1024, filters=None)
        pipeline = col.aggregate.call_args[0][0]
        vs_stage = next(s for s in pipeline if "$vectorSearch" in s)
        assert "filter" not in vs_stage["$vectorSearch"]

    def test_aggregation_failure_raises_runtime_error(self):
        col = MagicMock()
        col.aggregate.side_effect = Exception("Atlas connection error")
        executor = AtlasVectorSearchExecutor(col, _cfg())
        with pytest.raises(RuntimeError, match="Atlas Vector Search aggregation failed"):
            executor.search([0.1] * 1024)

    def test_index_name_from_config(self):
        col = _mock_collection([])
        executor = AtlasVectorSearchExecutor(col, _cfg(vector_index_name="custom_idx"))
        executor.search([0.1] * 1024)
        pipeline = col.aggregate.call_args[0][0]
        vs_stage = next(s for s in pipeline if "$vectorSearch" in s)
        assert vs_stage["$vectorSearch"]["index"] == "custom_idx"
