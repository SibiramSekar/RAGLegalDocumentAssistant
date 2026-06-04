"""Tests for src/evaluation/retrieval_metrics.py."""

from __future__ import annotations

from typing import List

import pytest

from src.evaluation.retrieval_metrics import RetrievalMetrics, RetrievalMetricsCalculator
from src.retrieval.context_builder import ContextChunk, RetrievalContext


def _context(chunks: List[ContextChunk], query: str = "test query") -> RetrievalContext:
    return RetrievalContext(
        query=query,
        chunks=chunks,
        total_chunks=len(chunks),
        strategy="top_k_ranked",
    )


def _chunk(source_file: str, score: float = 0.9) -> ContextChunk:
    return ContextChunk(
        text="Legal text content.",
        score=score,
        source_file=source_file,
        section_name="Section 1",
        page_number=1,
        jurisdiction="EU",
        document_type="Contract",
        chunk_index=0,
        source="vector",
    )


class TestRetrievalMetricsCalculator:
    def test_returns_retrieval_metrics(self):
        ctx = _context([_chunk("doc1.pdf"), _chunk("doc2.pdf")])
        result = RetrievalMetricsCalculator().calculate(ctx, ["doc1.pdf"])
        assert isinstance(result, RetrievalMetrics)

    def test_query_preserved(self):
        ctx = _context([_chunk("doc1.pdf")], query="contract obligations")
        result = RetrievalMetricsCalculator().calculate(ctx, [])
        assert result.query == "contract obligations"

    def test_retrieved_count_correct(self):
        ctx = _context([_chunk("a"), _chunk("b"), _chunk("c")])
        result = RetrievalMetricsCalculator().calculate(ctx, [])
        assert result.retrieved_count == 3

    # --- No ground truth ---

    def test_no_ground_truth_returns_none_metrics(self):
        ctx = _context([_chunk("doc1.pdf")])
        result = RetrievalMetricsCalculator().calculate(ctx, [])
        assert result.precision is None
        assert result.recall is None
        assert result.hit_rate is None

    # --- Precision ---

    def test_perfect_precision(self):
        ctx = _context([_chunk("a"), _chunk("b")])
        result = RetrievalMetricsCalculator().calculate(ctx, ["a", "b"])
        assert result.precision == pytest.approx(1.0)

    def test_zero_precision(self):
        ctx = _context([_chunk("c"), _chunk("d")])
        result = RetrievalMetricsCalculator().calculate(ctx, ["a", "b"])
        assert result.precision == pytest.approx(0.0)

    def test_partial_precision(self):
        ctx = _context([_chunk("a"), _chunk("irrelevant")])
        result = RetrievalMetricsCalculator().calculate(ctx, ["a", "b"])
        assert result.precision == pytest.approx(0.5)

    # --- Recall ---

    def test_perfect_recall(self):
        ctx = _context([_chunk("a"), _chunk("b"), _chunk("c")])
        result = RetrievalMetricsCalculator().calculate(ctx, ["a", "b"])
        assert result.recall == pytest.approx(1.0)

    def test_zero_recall(self):
        ctx = _context([_chunk("c"), _chunk("d")])
        result = RetrievalMetricsCalculator().calculate(ctx, ["a", "b"])
        assert result.recall == pytest.approx(0.0)

    def test_partial_recall(self):
        ctx = _context([_chunk("a")])
        result = RetrievalMetricsCalculator().calculate(ctx, ["a", "b"])
        assert result.recall == pytest.approx(0.5)

    # --- Hit Rate ---

    def test_hit_rate_one_when_any_relevant(self):
        ctx = _context([_chunk("a"), _chunk("irrelevant")])
        result = RetrievalMetricsCalculator().calculate(ctx, ["a"])
        assert result.hit_rate == pytest.approx(1.0)

    def test_hit_rate_zero_when_none_relevant(self):
        ctx = _context([_chunk("c")])
        result = RetrievalMetricsCalculator().calculate(ctx, ["a"])
        assert result.hit_rate == pytest.approx(0.0)

    # --- Edge cases ---

    def test_empty_context_with_ground_truth_gives_zero_metrics(self):
        ctx = _context([])
        result = RetrievalMetricsCalculator().calculate(ctx, ["a"])
        assert result.precision == pytest.approx(0.0)
        assert result.recall == pytest.approx(0.0)
        assert result.hit_rate == pytest.approx(0.0)
        assert result.retrieved_count == 0

    def test_empty_context_no_ground_truth_gives_none(self):
        ctx = _context([])
        result = RetrievalMetricsCalculator().calculate(ctx, [])
        assert result.precision is None
        assert result.retrieved_count == 0
