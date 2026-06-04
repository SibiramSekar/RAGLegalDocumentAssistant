"""Tests for src/generation/formatter.py — ResponseFormatter."""

from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.generation.citations import CitationEntry
from src.generation.formatter import ResponseFormatter


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "enable_citations": True,
        "response_format": "markdown",
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


def _entry(index: int = 1, formatted: str = "[Source: doc.pdf, §s1, Page 1]") -> CitationEntry:
    return CitationEntry(
        chunk_index=index,
        document_name="doc.pdf",
        section_name="s1",
        page_number=1,
        formatted=formatted,
    )


class TestResponseFormatterNoCitations:
    def test_no_citations_returns_raw_response_stripped(self):
        formatter = ResponseFormatter(_cfg(enable_citations=False))
        result = formatter.format("  The answer.  ", [])
        assert result == "The answer."

    def test_no_citation_entries_no_block_appended(self):
        formatter = ResponseFormatter(_cfg(enable_citations=True))
        result = formatter.format("Answer text.", [])
        assert "Sources" not in result

    def test_citations_disabled_no_block_even_with_entries(self):
        formatter = ResponseFormatter(_cfg(enable_citations=False))
        result = formatter.format("Answer.", [_entry()])
        assert "Sources" not in result


class TestResponseFormatterWithCitations:
    def test_citations_appended_after_response(self):
        formatter = ResponseFormatter(_cfg())
        result = formatter.format("The answer.", [_entry()])
        assert "The answer." in result
        assert "Sources" in result

    def test_citation_formatted_string_in_output(self):
        formatter = ResponseFormatter(_cfg())
        result = formatter.format("Answer.", [_entry(formatted="[Source: EU_Reg.pdf, §4(a), Page 5]")])
        assert "[Source: EU_Reg.pdf, §4(a), Page 5]" in result

    def test_multiple_citations_all_present(self):
        formatter = ResponseFormatter(_cfg())
        entries = [_entry(i, f"[Source: doc{i}.pdf]") for i in range(1, 4)]
        result = formatter.format("Answer.", entries)
        for i in range(1, 4):
            assert f"[Source: doc{i}.pdf]" in result

    def test_empty_formatted_citation_skipped(self):
        formatter = ResponseFormatter(_cfg())
        entries = [CitationEntry(chunk_index=1, document_name="", section_name=None, page_number=0, formatted="")]
        result = formatter.format("Answer.", entries)
        # No citation rendered since formatted is empty.
        assert result.count("- [1]") == 0

    def test_response_appears_before_sources_block(self):
        formatter = ResponseFormatter(_cfg())
        result = formatter.format("The legal answer.", [_entry()])
        answer_pos = result.index("The legal answer.")
        sources_pos = result.index("Sources")
        assert answer_pos < sources_pos

    def test_format_returns_string(self):
        formatter = ResponseFormatter(_cfg())
        result = formatter.format("Answer.", [_entry()])
        assert isinstance(result, str)

    def test_raw_response_stripped(self):
        formatter = ResponseFormatter(_cfg())
        result = formatter.format("\n\n  Answer text.  \n", [])
        assert result.startswith("Answer text.")
