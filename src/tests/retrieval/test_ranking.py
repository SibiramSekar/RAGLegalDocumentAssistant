"""Tests for src/retrieval/ranking.py"""

from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.retrieval.ranking import RERANKER_REGISTRY, Ranker
from src.retrieval.scorer import SearchResult


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "similarity_threshold": 0.75,
        "top_k": 5,
        "enable_reranking": False,
        "reranker_provider": None,
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


def _result(chunk_id: str, score: float) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text_content=f"text {chunk_id}",
        metadata={},
        score=score,
        source="vector",
    )


class TestRankerConstruction:
    def test_valid_threshold_constructs_ok(self):
        ranker = Ranker(_cfg(similarity_threshold=0.75))
        assert ranker is not None

    def test_threshold_zero_is_valid(self):
        ranker = Ranker(_cfg(similarity_threshold=0.0))
        assert ranker is not None

    def test_threshold_one_is_valid(self):
        ranker = Ranker(_cfg(similarity_threshold=1.0))
        assert ranker is not None

    def test_threshold_below_zero_raises(self):
        with pytest.raises(ValueError, match="similarity_threshold"):
            Ranker(_cfg(similarity_threshold=-0.1))

    def test_threshold_above_one_raises(self):
        with pytest.raises(ValueError, match="similarity_threshold"):
            Ranker(_cfg(similarity_threshold=1.1))


class TestRankerRank:
    def test_empty_input_returns_empty(self):
        ranker = Ranker(_cfg())
        assert ranker.rank([]) == []

    def test_below_threshold_filtered_out(self):
        ranker = Ranker(_cfg(similarity_threshold=0.75))
        results = [_result("a", 0.9), _result("b", 0.5)]
        ranked = ranker.rank(results)
        ids = [r.chunk_id for r in ranked]
        assert "b" not in ids
        assert "a" in ids

    def test_at_threshold_included(self):
        ranker = Ranker(_cfg(similarity_threshold=0.75))
        results = [_result("exact", 0.75)]
        ranked = ranker.rank(results)
        assert len(ranked) == 1
        assert ranked[0].chunk_id == "exact"

    def test_results_sorted_descending(self):
        ranker = Ranker(_cfg(similarity_threshold=0.0))
        results = [_result("a", 0.5), _result("b", 0.9), _result("c", 0.7)]
        ranked = ranker.rank(results)
        scores = [r.score for r in ranked]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_cap_applied(self):
        ranker = Ranker(_cfg(similarity_threshold=0.0, top_k=3))
        results = [_result(str(i), float(i) / 10) for i in range(10)]
        ranked = ranker.rank(results)
        assert len(ranked) <= 3

    def test_top_k_override_respected(self):
        ranker = Ranker(_cfg(similarity_threshold=0.0, top_k=10))
        results = [_result(str(i), 0.9) for i in range(10)]
        ranked = ranker.rank(results, top_k=3)
        assert len(ranked) <= 3

    def test_all_below_threshold_returns_empty(self):
        ranker = Ranker(_cfg(similarity_threshold=0.9))
        results = [_result("a", 0.1), _result("b", 0.2)]
        ranked = ranker.rank(results)
        assert ranked == []

    def test_threshold_zero_includes_all(self):
        ranker = Ranker(_cfg(similarity_threshold=0.0, top_k=100))
        results = [_result(str(i), float(i) / 100) for i in range(10)]
        ranked = ranker.rank(results)
        assert len(ranked) == 10


class TestRerankerExtensionPoint:
    def test_reranker_registry_is_dict(self):
        assert isinstance(RERANKER_REGISTRY, dict)

    def test_reranking_disabled_does_not_call_registry(self):
        ranker = Ranker(_cfg(enable_reranking=False))
        results = [_result("a", 0.9)]
        ranked = ranker.rank(results)
        assert ranked[0].chunk_id == "a"

    def test_reranking_enabled_with_missing_provider_falls_back(self):
        ranker = Ranker(
            _cfg(enable_reranking=True, reranker_provider="nonexistent_provider")
        )
        results = [_result("a", 0.9), _result("b", 0.8)]
        ranked = ranker.rank(results)
        # Should degrade gracefully — standard ranking still applied.
        assert len(ranked) == 2

    def test_reranking_enabled_no_provider_falls_back(self):
        ranker = Ranker(
            _cfg(enable_reranking=True, reranker_provider=None)
        )
        results = [_result("a", 0.9)]
        ranked = ranker.rank(results)
        assert len(ranked) == 1
