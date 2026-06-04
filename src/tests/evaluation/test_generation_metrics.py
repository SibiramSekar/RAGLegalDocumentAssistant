"""Tests for src/evaluation/generation_metrics.py."""

from __future__ import annotations

from typing import List
from unittest.mock import MagicMock

import pytest

from src.evaluation.generation_metrics import GenerationMetrics, GenerationMetricsCalculator
from src.generation.citations import CitationEntry
from src.generation.orchestrator import GenerationResult
from src.retrieval.context_builder import ContextChunk, RetrievalContext


def _context(query: str = "test") -> RetrievalContext:
    chunk = ContextChunk(
        text="Legal clause content.",
        score=0.9,
        source_file="doc.pdf",
        section_name="s1",
        page_number=1,
        jurisdiction="EU",
        document_type="Contract",
        chunk_index=0,
        source="vector",
    )
    return RetrievalContext(
        query=query,
        chunks=[chunk],
        total_chunks=1,
        strategy="top_k_ranked",
    )


def _citation(index: int = 1) -> CitationEntry:
    return CitationEntry(
        chunk_index=index,
        document_name="doc.pdf",
        section_name="s1",
        page_number=1,
        formatted="[Source: doc.pdf, §s1, Page 1]",
    )


def _result(
    answer: str = "The penalty is...",
    citations: List[CitationEntry] = None,
    fallback_used: bool = False,
    guardrail_triggered: bool = False,
    query: str = "test",
) -> GenerationResult:
    if citations is None:
        citations = [_citation()]
    return GenerationResult(
        answer=answer,
        citations=citations,
        context=_context(query=query),
        fallback_used=fallback_used,
        guardrail_triggered=guardrail_triggered,
    )


class TestGenerationMetricsCalculator:
    def test_returns_generation_metrics(self):
        result = _result()
        metrics = GenerationMetricsCalculator().calculate(result, [])
        assert isinstance(metrics, GenerationMetrics)

    def test_query_from_context(self):
        result = _result(query="contract obligations")
        metrics = GenerationMetricsCalculator().calculate(result, [])
        assert metrics.query == "contract obligations"

    # --- Grounding ---

    def test_grounded_when_no_fallback(self):
        result = _result(fallback_used=False)
        metrics = GenerationMetricsCalculator().calculate(result, [])
        assert metrics.grounded is True

    def test_not_grounded_when_fallback_used(self):
        result = _result(fallback_used=True)
        metrics = GenerationMetricsCalculator().calculate(result, [])
        assert metrics.grounded is False

    def test_guardrail_triggered_flag_captured(self):
        result = _result(guardrail_triggered=True, citations=[])
        metrics = GenerationMetricsCalculator().calculate(result, [])
        assert metrics.guardrail_triggered is True

    def test_fallback_flag_captured(self):
        result = _result(fallback_used=True)
        metrics = GenerationMetricsCalculator().calculate(result, [])
        assert metrics.fallback_used is True

    # --- Citations ---

    def test_citations_present_when_citations_exist(self):
        result = _result(citations=[_citation()])
        metrics = GenerationMetricsCalculator().calculate(result, [])
        assert metrics.citations_present is True
        assert metrics.citation_count == 1

    def test_citations_absent_when_empty(self):
        result = _result(citations=[])
        metrics = GenerationMetricsCalculator().calculate(result, [])
        assert metrics.citations_present is False
        assert metrics.citation_count == 0

    def test_citation_count_matches(self):
        result = _result(citations=[_citation(1), _citation(2), _citation(3)])
        metrics = GenerationMetricsCalculator().calculate(result, [])
        assert metrics.citation_count == 3

    # --- Answer Relevance ---

    def test_relevance_none_when_no_keywords(self):
        result = _result(answer="The clause states...")
        metrics = GenerationMetricsCalculator().calculate(result, [])
        assert metrics.answer_relevance is None

    def test_perfect_relevance_when_all_keywords_present(self):
        result = _result(answer="The penalty clause and liability section apply.")
        metrics = GenerationMetricsCalculator().calculate(result, ["penalty", "liability"])
        assert metrics.answer_relevance == pytest.approx(1.0)

    def test_zero_relevance_when_no_keywords_present(self):
        result = _result(answer="No relevant information found.")
        metrics = GenerationMetricsCalculator().calculate(result, ["penalty", "liability"])
        assert metrics.answer_relevance == pytest.approx(0.0)

    def test_partial_relevance(self):
        result = _result(answer="The penalty applies.")
        metrics = GenerationMetricsCalculator().calculate(result, ["penalty", "liability"])
        assert metrics.answer_relevance == pytest.approx(0.5)

    def test_relevance_is_case_insensitive(self):
        result = _result(answer="The PENALTY clause is enforced.")
        metrics = GenerationMetricsCalculator().calculate(result, ["penalty"])
        assert metrics.answer_relevance == pytest.approx(1.0)
