"""Tests for src/generation/guardrails.py — GuardrailValidator."""

from __future__ import annotations

import pytest

from src.generation.guardrails import (
    CANNOT_ANSWER_PHRASE,
    GuardrailResult,
    GuardrailValidator,
)
from src.retrieval.context_builder import ContextChunk, RetrievalContext


def _make_chunk() -> ContextChunk:
    return ContextChunk(
        text="Legal text.",
        score=0.9,
        source_file="doc.pdf",
        section_name="s1",
        page_number=1,
        jurisdiction="EU",
        document_type="Regulation",
        chunk_index=0,
        source="vector",
    )


def _context_with_chunks(n: int = 1) -> RetrievalContext:
    chunks = [_make_chunk() for _ in range(n)]
    return RetrievalContext(
        query="test query",
        chunks=chunks,
        total_chunks=n,
        strategy="top_k_ranked",
    )


def _empty_context() -> RetrievalContext:
    return RetrievalContext(
        query="test query",
        chunks=[],
        total_chunks=0,
        strategy="top_k_ranked",
    )


class TestGuardrailResult:
    def test_guardrail_result_is_frozen(self):
        result = GuardrailResult(passed=True)
        with pytest.raises((AttributeError, TypeError)):
            result.passed = False  # type: ignore

    def test_default_reason_is_empty(self):
        result = GuardrailResult(passed=True)
        assert result.reason == ""

    def test_failed_result_carries_reason(self):
        result = GuardrailResult(passed=False, reason="Something wrong")
        assert result.reason == "Something wrong"


class TestGuardrailValidator:
    def setup_method(self):
        self.validator = GuardrailValidator()

    def test_valid_query_and_context_passes(self):
        result = self.validator.validate("What are the obligations?", _context_with_chunks())
        assert result.passed is True

    def test_empty_query_fails(self):
        result = self.validator.validate("", _context_with_chunks())
        assert result.passed is False

    def test_whitespace_query_fails(self):
        result = self.validator.validate("   ", _context_with_chunks())
        assert result.passed is False

    def test_empty_context_fails(self):
        result = self.validator.validate("Valid query", _empty_context())
        assert result.passed is False

    def test_empty_context_failure_reason_not_empty(self):
        result = self.validator.validate("Valid query", _empty_context())
        assert len(result.reason) > 0

    def test_empty_query_failure_reason_not_empty(self):
        result = self.validator.validate("", _context_with_chunks())
        assert len(result.reason) > 0

    def test_multiple_chunks_passes(self):
        result = self.validator.validate("Query?", _context_with_chunks(n=5))
        assert result.passed is True

    def test_cannot_answer_phrase_is_documented_string(self):
        assert CANNOT_ANSWER_PHRASE == "I cannot answer this query based on the provided library."

    def test_empty_query_checked_before_context(self):
        """Empty query should fail even when context is also empty — checked first."""
        result = self.validator.validate("", _empty_context())
        assert result.passed is False
        assert "empty" in result.reason.lower() or "query" in result.reason.lower()
