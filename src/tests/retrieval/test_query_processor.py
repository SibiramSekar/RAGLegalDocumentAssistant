"""Tests for src/retrieval/query_processor.py"""

from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.retrieval.query_processor import ProcessedQuery, QueryProcessor


def _cfg(**kwargs) -> AppConfig:
    return AppConfig(**kwargs)


class TestProcessedQuery:
    def test_is_frozen(self):
        pq = ProcessedQuery(text="hello")
        with pytest.raises((AttributeError, TypeError)):
            pq.text = "changed"  # type: ignore[misc]

    def test_text_accessible(self):
        pq = ProcessedQuery(text="test query")
        assert pq.text == "test query"


class TestQueryProcessorProcess:
    def test_returns_processed_query(self):
        proc = QueryProcessor(_cfg())
        result = proc.process("What is the governing law?")
        assert isinstance(result, ProcessedQuery)

    def test_strips_leading_trailing_whitespace(self):
        proc = QueryProcessor(_cfg())
        result = proc.process("  legal obligation  ")
        assert result.text == "legal obligation"

    def test_strips_newlines(self):
        proc = QueryProcessor(_cfg())
        result = proc.process("\ncontract clause\n")
        assert result.text == "contract clause"

    def test_preserves_internal_whitespace(self):
        proc = QueryProcessor(_cfg())
        result = proc.process("What are the   obligations of the party?")
        assert "   " in result.text

    def test_empty_string_raises_value_error(self):
        proc = QueryProcessor(_cfg())
        with pytest.raises(ValueError, match="empty"):
            proc.process("")

    def test_whitespace_only_raises_value_error(self):
        proc = QueryProcessor(_cfg())
        with pytest.raises(ValueError, match="empty"):
            proc.process("   \n\t  ")

    def test_non_empty_query_succeeds(self):
        proc = QueryProcessor(_cfg())
        result = proc.process("arbitration clause")
        assert result.text == "arbitration clause"

    def test_query_rewriting_disabled_passes_through(self):
        proc = QueryProcessor(_cfg(enable_query_rewriting=False))
        result = proc.process("contract obligations")
        assert result.text == "contract obligations"

    def test_query_rewriting_enabled_passes_through_unchanged(self):
        # Rewriting is a no-op in Phase 3 even when flag is True.
        proc = QueryProcessor(_cfg(enable_query_rewriting=True))
        result = proc.process("statutory duties")
        assert result.text == "statutory duties"

    def test_long_query_accepted(self):
        proc = QueryProcessor(_cfg())
        long_query = "obligation " * 100
        result = proc.process(long_query)
        assert len(result.text) > 0
