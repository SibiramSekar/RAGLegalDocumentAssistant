"""Tests for src/retrieval/scorer.py"""

from __future__ import annotations

import pytest

from src.retrieval.scorer import (
    SearchResult,
    normalize_scores,
    reciprocal_rank_fusion,
)


def _result(chunk_id: str, score: float, source: str = "vector") -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text_content=f"text for {chunk_id}",
        metadata={},
        score=score,
        source=source,
    )


class TestSearchResultDataclass:
    def test_fields_accessible(self):
        r = _result("abc", 0.9)
        assert r.chunk_id == "abc"
        assert r.score == 0.9
        assert r.source == "vector"

    def test_metadata_defaults_to_empty_dict(self):
        r = SearchResult(
            chunk_id="x", text_content="t", metadata={}, score=0.5, source="vector"
        )
        assert r.metadata == {}


class TestNormalizeScores:
    def test_empty_list_returns_empty(self):
        assert normalize_scores([]) == []

    def test_single_result_unchanged(self):
        result = normalize_scores([_result("a", 0.7)])
        assert result[0].score == 0.7

    def test_all_identical_scores_unchanged(self):
        results = [_result("a", 0.5), _result("b", 0.5), _result("c", 0.5)]
        normalized = normalize_scores(results)
        assert all(r.score == 0.5 for r in normalized)

    def test_min_score_becomes_zero(self):
        results = [_result("a", 0.2), _result("b", 0.8)]
        normalized = normalize_scores(results)
        scores = {r.chunk_id: r.score for r in normalized}
        assert scores["a"] == pytest.approx(0.0)

    def test_max_score_becomes_one(self):
        results = [_result("a", 0.2), _result("b", 0.8)]
        normalized = normalize_scores(results)
        scores = {r.chunk_id: r.score for r in normalized}
        assert scores["b"] == pytest.approx(1.0)

    def test_order_preserved(self):
        results = [_result("a", 0.9), _result("b", 0.3), _result("c", 0.6)]
        normalized = normalize_scores(results)
        ids = [r.chunk_id for r in normalized]
        assert ids == ["a", "b", "c"]

    def test_chunk_id_and_text_preserved(self):
        results = [_result("abc", 0.5), _result("xyz", 0.9)]
        normalized = normalize_scores(results)
        ids = {r.chunk_id for r in normalized}
        assert ids == {"abc", "xyz"}


class TestReciprocalRankFusion:
    def test_empty_lists_return_empty(self):
        assert reciprocal_rank_fusion([], [], 0.8, 0.2) == []

    def test_vector_only_results_returned(self):
        vec = [_result("a", 0.9), _result("b", 0.7)]
        merged = reciprocal_rank_fusion(vec, [], 0.8, 0.2)
        ids = {r.chunk_id for r in merged}
        assert ids == {"a", "b"}

    def test_keyword_only_results_returned(self):
        kw = [_result("x", 0.8, "keyword"), _result("y", 0.6, "keyword")]
        merged = reciprocal_rank_fusion([], kw, 0.8, 0.2)
        ids = {r.chunk_id for r in merged}
        assert ids == {"x", "y"}

    def test_union_of_both_lists(self):
        vec = [_result("a", 0.9), _result("b", 0.7)]
        kw = [_result("b", 0.8, "keyword"), _result("c", 0.6, "keyword")]
        merged = reciprocal_rank_fusion(vec, kw, 0.8, 0.2)
        ids = {r.chunk_id for r in merged}
        assert ids == {"a", "b", "c"}

    def test_deduplication_on_chunk_id(self):
        vec = [_result("shared", 0.9)]
        kw = [_result("shared", 0.8, "keyword")]
        merged = reciprocal_rank_fusion(vec, kw, 0.8, 0.2)
        assert len(merged) == 1

    def test_source_set_to_hybrid_for_overlap(self):
        vec = [_result("shared", 0.9)]
        kw = [_result("shared", 0.8, "keyword")]
        merged = reciprocal_rank_fusion(vec, kw, 0.8, 0.2)
        assert merged[0].source == "hybrid"

    def test_results_ordered_descending(self):
        vec = [_result("a", 0.9), _result("b", 0.7), _result("c", 0.5)]
        merged = reciprocal_rank_fusion(vec, [], 0.8, 0.2)
        scores = [r.score for r in merged]
        assert scores == sorted(scores, reverse=True)

    def test_higher_ranked_in_vector_gets_higher_fused_score(self):
        vec = [_result("top", 0.95), _result("bottom", 0.3)]
        merged = reciprocal_rank_fusion(vec, [], 0.8, 0.2)
        top_score = next(r.score for r in merged if r.chunk_id == "top")
        bottom_score = next(r.score for r in merged if r.chunk_id == "bottom")
        assert top_score > bottom_score

    def test_vector_weight_dominates_over_keyword(self):
        vec = [_result("vec_top", 0.9)]
        kw = [_result("kw_top", 0.9, "keyword")]
        merged = reciprocal_rank_fusion(vec, kw, 0.9, 0.1)
        scores = {r.chunk_id: r.score for r in merged}
        # vec_top should score higher because vector_weight is 0.9
        assert scores["vec_top"] > scores["kw_top"]
