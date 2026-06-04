"""Tests for src/retrieval/hybrid_search.py"""

from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

from src.core.config import AppConfig
from src.retrieval.hybrid_search import HybridSearchExecutor
from src.retrieval.scorer import SearchResult


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "enable_vector_search": True,
        "enable_keyword_search": True,
        "enable_hybrid_search": True,
        "vector_weight": 0.8,
        "keyword_weight": 0.2,
        "top_k": 5,
        "vector_index_name": "vector_index",
        "embedding_dimensions": 1024,
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


def _result(chunk_id: str, score: float, source: str = "vector") -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text_content=f"text {chunk_id}",
        metadata={},
        score=score,
        source=source,
    )


def _mock_vector_executor(results: List[SearchResult]) -> MagicMock:
    mock = MagicMock()
    mock.search.return_value = results
    return mock


def _mock_collection_no_aggregate() -> MagicMock:
    col = MagicMock()
    col.aggregate.return_value = iter([])
    return col


class TestHybridSearchVectorOnly:
    def test_returns_vector_results_when_keyword_disabled(self):
        col = _mock_collection_no_aggregate()
        executor = HybridSearchExecutor(
            col, _cfg(enable_keyword_search=False, enable_hybrid_search=False)
        )
        with patch.object(
            executor._vector_executor, "search", return_value=[_result("a", 0.9)]
        ):
            results = executor.search([0.1] * 1024, "query")
        ids = [r.chunk_id for r in results]
        assert "a" in ids

    def test_returns_vector_results_when_hybrid_disabled(self):
        col = _mock_collection_no_aggregate()
        executor = HybridSearchExecutor(
            col, _cfg(enable_hybrid_search=False)
        )
        with patch.object(
            executor._vector_executor, "search", return_value=[_result("v1", 0.9)]
        ):
            results = executor.search([0.1] * 1024, "query")
        ids = [r.chunk_id for r in results]
        assert "v1" in ids


class TestHybridSearchKeywordFallback:
    def test_keyword_only_when_vector_disabled(self):
        col = _mock_collection_no_aggregate()
        col.aggregate.return_value = iter([
            {"_id": "k1", "text_content": "keyword match", "metadata": {}, "score": 0.7}
        ])
        executor = HybridSearchExecutor(
            col, _cfg(enable_vector_search=False)
        )
        results = executor.search(None, "obligation", filters=None)
        assert len(results) >= 1

    def test_both_disabled_returns_empty(self):
        col = _mock_collection_no_aggregate()
        executor = HybridSearchExecutor(
            col, _cfg(enable_vector_search=False, enable_keyword_search=False)
        )
        results = executor.search(None, "query")
        assert results == []

    def test_none_query_vector_triggers_keyword_fallback(self):
        col = _mock_collection_no_aggregate()
        executor = HybridSearchExecutor(col, _cfg())
        with patch.object(executor, "_run_keyword_search", return_value=[_result("k1", 0.8, "keyword")]):
            results = executor.search(None, "query")
        ids = [r.chunk_id for r in results]
        assert "k1" in ids


class TestHybridSearchFusion:
    def test_fused_results_contain_all_ids(self):
        col = _mock_collection_no_aggregate()
        executor = HybridSearchExecutor(col, _cfg())
        vec_results = [_result("v1", 0.9), _result("shared", 0.8)]
        kw_results = [_result("k1", 0.75, "keyword"), _result("shared", 0.7, "keyword")]
        with patch.object(executor._vector_executor, "search", return_value=vec_results):
            with patch.object(executor, "_run_keyword_search", return_value=kw_results):
                results = executor.search([0.1] * 1024, "query")
        ids = {r.chunk_id for r in results}
        assert "v1" in ids
        assert "k1" in ids
        assert "shared" in ids

    def test_deduplication_in_fused_results(self):
        col = _mock_collection_no_aggregate()
        executor = HybridSearchExecutor(col, _cfg())
        vec_results = [_result("shared", 0.9)]
        kw_results = [_result("shared", 0.8, "keyword")]
        with patch.object(executor._vector_executor, "search", return_value=vec_results):
            with patch.object(executor, "_run_keyword_search", return_value=kw_results):
                results = executor.search([0.1] * 1024, "query")
        shared = [r for r in results if r.chunk_id == "shared"]
        assert len(shared) == 1


class TestKeywordSearchFailureResilience:
    def test_keyword_failure_returns_vector_results(self):
        col = MagicMock()
        col.aggregate.side_effect = Exception("Atlas search unavailable")
        executor = HybridSearchExecutor(col, _cfg())
        vec_results = [_result("v1", 0.9)]
        with patch.object(executor._vector_executor, "search", return_value=vec_results):
            results = executor.search([0.1] * 1024, "query")
        ids = [r.chunk_id for r in results]
        assert "v1" in ids
