"""Tests for src/generation/prompt_manager.py — PromptManager."""

from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.generation.prompt_manager import PromptManager
from src.generation.prompts import DEFAULT_PROMPTS
from src.retrieval.context_builder import ContextChunk, RetrievalContext


def _make_chunk(
    text: str = "Legal clause text.",
    source_file: str = "doc.pdf",
    section_name: str | None = "Section 4(a)",
    page_number: int = 12,
) -> ContextChunk:
    return ContextChunk(
        text=text,
        score=0.9,
        source_file=source_file,
        section_name=section_name,
        page_number=page_number,
        jurisdiction="EU",
        document_type="Regulation",
        chunk_index=0,
        source="vector",
    )


def _make_context(chunks: list[ContextChunk], query: str = "What are the obligations?") -> RetrievalContext:
    return RetrievalContext(
        query=query,
        chunks=chunks,
        total_chunks=len(chunks),
        strategy="top_k_ranked",
    )


class TestPromptManagerAssemble:
    def test_system_prompt_present_in_assembled(self):
        pm = PromptManager()
        ctx = _make_context([_make_chunk()])
        prompt = pm.assemble(ctx)
        assert "strictly using the provided legal document context" in prompt

    def test_user_query_present_in_assembled(self):
        pm = PromptManager()
        ctx = _make_context([_make_chunk()], query="What is the penalty?")
        prompt = pm.assemble(ctx)
        assert "What is the penalty?" in prompt

    def test_chunk_text_injected(self):
        pm = PromptManager()
        ctx = _make_context([_make_chunk(text="Processors must notify within 72 hours.")])
        prompt = pm.assemble(ctx)
        assert "Processors must notify within 72 hours." in prompt

    def test_source_file_present_in_context_block(self):
        pm = PromptManager()
        ctx = _make_context([_make_chunk(source_file="EU_Data_Regulation.pdf")])
        prompt = pm.assemble(ctx)
        assert "EU_Data_Regulation.pdf" in prompt

    def test_section_name_present_when_set(self):
        pm = PromptManager()
        ctx = _make_context([_make_chunk(section_name="§ 4.2 Obligations")])
        prompt = pm.assemble(ctx)
        assert "§ 4.2 Obligations" in prompt

    def test_page_number_present_when_non_zero(self):
        pm = PromptManager()
        ctx = _make_context([_make_chunk(page_number=7)])
        prompt = pm.assemble(ctx)
        assert "7" in prompt

    def test_empty_context_produces_valid_prompt(self):
        pm = PromptManager()
        ctx = _make_context([], query="Any question")
        prompt = pm.assemble(ctx)
        assert "No context available" in prompt
        assert "Any question" in prompt

    def test_multiple_chunks_all_present(self):
        pm = PromptManager()
        chunks = [_make_chunk(text=f"Chunk {i}") for i in range(3)]
        ctx = _make_context(chunks)
        prompt = pm.assemble(ctx)
        for i in range(3):
            assert f"Chunk {i}" in prompt

    def test_cannot_answer_phrase_in_system_prompt(self):
        pm = PromptManager()
        ctx = _make_context([_make_chunk()])
        prompt = pm.assemble(ctx)
        assert "I cannot answer this query based on the provided library" in prompt

    def test_assemble_returns_string(self):
        pm = PromptManager()
        ctx = _make_context([_make_chunk()])
        result = pm.assemble(ctx)
        assert isinstance(result, str)
        assert len(result) > 0
