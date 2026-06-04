"""Tests for src/generation/citations.py — CitationEngine."""

from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.generation.citations import CitationEngine, CitationEntry
from src.retrieval.context_builder import ContextChunk, RetrievalContext


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "enable_citations": True,
        "show_document_name": True,
        "show_section_name": True,
        "show_page_number": True,
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


def _make_chunk(
    source_file: str = "EU_Data_Regulation.pdf",
    section_name: str | None = "Section 4(a)",
    page_number: int = 12,
) -> ContextChunk:
    return ContextChunk(
        text="Relevant legal text.",
        score=0.9,
        source_file=source_file,
        section_name=section_name,
        page_number=page_number,
        jurisdiction="EU",
        document_type="Regulation",
        chunk_index=0,
        source="vector",
    )


def _make_context(chunks: list[ContextChunk]) -> RetrievalContext:
    return RetrievalContext(
        query="test",
        chunks=chunks,
        total_chunks=len(chunks),
        strategy="top_k_ranked",
    )


class TestCitationEngineDisabled:
    def test_disabled_returns_empty_list(self):
        engine = CitationEngine(_cfg(enable_citations=False))
        ctx = _make_context([_make_chunk()])
        assert engine.build_citations(ctx) == []

    def test_disabled_with_multiple_chunks_still_empty(self):
        engine = CitationEngine(_cfg(enable_citations=False))
        ctx = _make_context([_make_chunk(), _make_chunk()])
        assert engine.build_citations(ctx) == []


class TestCitationEngineEnabled:
    def test_returns_one_entry_per_chunk(self):
        engine = CitationEngine(_cfg())
        ctx = _make_context([_make_chunk(), _make_chunk()])
        entries = engine.build_citations(ctx)
        assert len(entries) == 2

    def test_chunk_index_is_one_based(self):
        engine = CitationEngine(_cfg())
        ctx = _make_context([_make_chunk(), _make_chunk()])
        entries = engine.build_citations(ctx)
        assert entries[0].chunk_index == 1
        assert entries[1].chunk_index == 2

    def test_document_name_present_when_enabled(self):
        engine = CitationEngine(_cfg(show_document_name=True))
        ctx = _make_context([_make_chunk(source_file="contract.pdf")])
        entry = engine.build_citations(ctx)[0]
        assert "contract.pdf" in entry.formatted

    def test_document_name_hidden_when_disabled(self):
        engine = CitationEngine(_cfg(show_document_name=False))
        ctx = _make_context([_make_chunk(source_file="contract.pdf")])
        entry = engine.build_citations(ctx)[0]
        assert "contract.pdf" not in entry.formatted
        assert entry.document_name == ""

    def test_section_name_present_when_enabled(self):
        engine = CitationEngine(_cfg(show_section_name=True))
        ctx = _make_context([_make_chunk(section_name="Section 4(a)")])
        entry = engine.build_citations(ctx)[0]
        assert "Section 4(a)" in entry.formatted

    def test_section_name_hidden_when_disabled(self):
        engine = CitationEngine(_cfg(show_section_name=False))
        ctx = _make_context([_make_chunk(section_name="Section 4(a)")])
        entry = engine.build_citations(ctx)[0]
        assert "Section 4(a)" not in entry.formatted
        assert entry.section_name is None

    def test_page_number_present_when_enabled(self):
        engine = CitationEngine(_cfg(show_page_number=True))
        ctx = _make_context([_make_chunk(page_number=12)])
        entry = engine.build_citations(ctx)[0]
        assert "12" in entry.formatted

    def test_page_number_hidden_when_disabled(self):
        engine = CitationEngine(_cfg(show_page_number=False))
        ctx = _make_context([_make_chunk(page_number=12)])
        entry = engine.build_citations(ctx)[0]
        assert "Page 12" not in entry.formatted
        assert entry.page_number == 0

    def test_format_matches_documented_source_bracket(self):
        """Format must match: [Source: doc.pdf, §Section 4(a), Page 12]"""
        engine = CitationEngine(_cfg())
        ctx = _make_context(
            [_make_chunk(source_file="EU_Data_Regulation.pdf", section_name="Section 4(a)", page_number=12)]
        )
        entry = engine.build_citations(ctx)[0]
        assert entry.formatted == "[Source: EU_Data_Regulation.pdf, §Section 4(a), Page 12]"

    def test_no_section_or_page_still_renders(self):
        engine = CitationEngine(_cfg())
        ctx = _make_context([_make_chunk(section_name=None, page_number=0)])
        entry = engine.build_citations(ctx)[0]
        assert entry.formatted.startswith("[Source:")
        assert "None" not in entry.formatted

    def test_empty_context_returns_empty_list(self):
        engine = CitationEngine(_cfg())
        ctx = _make_context([])
        assert engine.build_citations(ctx) == []

    def test_citation_entry_is_dataclass(self):
        entry = CitationEntry(
            chunk_index=1,
            document_name="doc.pdf",
            section_name="s1",
            page_number=1,
            formatted="[Source: doc.pdf]",
        )
        assert entry.chunk_index == 1

    def test_section_prefixed_with_section_sign(self):
        engine = CitationEngine(_cfg())
        ctx = _make_context([_make_chunk(section_name="4.2")])
        entry = engine.build_citations(ctx)[0]
        assert "§4.2" in entry.formatted
