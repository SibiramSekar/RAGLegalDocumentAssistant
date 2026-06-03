"""Tests for src/retrieval/context_builder.py"""

from __future__ import annotations

from typing import List

import pytest

from src.core.config import AppConfig
from src.retrieval.context_builder import (
    STRATEGY_REGISTRY,
    ContextBuilder,
    ContextChunk,
    RetrievalContext,
)
from src.retrieval.scorer import SearchResult


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "max_context_chunks": 8,
        "context_max_tokens": 12000,
        "context_builder_strategy": "top_k_ranked",
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


def _result(
    chunk_id: str = "c1",
    score: float = 0.9,
    text: str = "Sample legal text.",
    jurisdiction: str = "EU",
    doc_type: str = "Contract",
    source_file: str = "doc.pdf",
    page: int = 1,
    chunk_index: int = 0,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text_content=text,
        metadata={
            "jurisdiction": jurisdiction,
            "document_type": doc_type,
            "source_file": source_file,
            "section_name": "Section 1",
            "page_number": page,
            "chunk_index": chunk_index,
        },
        score=score,
        source="vector",
    )


def _make_results(n: int) -> List[SearchResult]:
    return [_result(chunk_id=str(i), score=0.9 - i * 0.05) for i in range(n)]


class TestContextBuilderConstruction:
    def test_valid_strategy_constructs_ok(self):
        builder = ContextBuilder(_cfg())
        assert builder is not None

    def test_invalid_strategy_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown context_builder_strategy"):
            ContextBuilder(_cfg(context_builder_strategy="nonexistent"))


class TestStrategyRegistry:
    def test_top_k_ranked_in_registry(self):
        assert "top_k_ranked" in STRATEGY_REGISTRY

    def test_registry_values_callable(self):
        for fn in STRATEGY_REGISTRY.values():
            assert callable(fn)


class TestContextBuilderBuild:
    def test_returns_retrieval_context(self):
        builder = ContextBuilder(_cfg())
        ctx = builder.build(_make_results(3), "query text")
        assert isinstance(ctx, RetrievalContext)

    def test_query_preserved_in_context(self):
        builder = ContextBuilder(_cfg())
        ctx = builder.build(_make_results(2), "contract obligations")
        assert ctx.query == "contract obligations"

    def test_strategy_name_in_context(self):
        builder = ContextBuilder(_cfg())
        ctx = builder.build(_make_results(2), "query")
        assert ctx.strategy == "top_k_ranked"

    def test_chunks_are_context_chunk_instances(self):
        builder = ContextBuilder(_cfg())
        ctx = builder.build(_make_results(3), "query")
        assert all(isinstance(c, ContextChunk) for c in ctx.chunks)

    def test_max_context_chunks_cap(self):
        builder = ContextBuilder(_cfg(max_context_chunks=3))
        ctx = builder.build(_make_results(10), "query")
        assert len(ctx.chunks) <= 3

    def test_total_chunks_matches_len_chunks(self):
        builder = ContextBuilder(_cfg())
        ctx = builder.build(_make_results(4), "query")
        assert ctx.total_chunks == len(ctx.chunks)

    def test_empty_results_returns_empty_context(self):
        builder = ContextBuilder(_cfg())
        ctx = builder.build([], "query")
        assert ctx.chunks == []
        assert ctx.total_chunks == 0

    def test_metadata_extracted_into_context_chunk(self):
        builder = ContextBuilder(_cfg())
        results = [_result(jurisdiction="US", doc_type="Statute", page=3)]
        ctx = builder.build(results, "query")
        chunk = ctx.chunks[0]
        assert chunk.jurisdiction == "US"
        assert chunk.document_type == "Statute"
        assert chunk.page_number == 3

    def test_score_preserved_in_context_chunk(self):
        builder = ContextBuilder(_cfg())
        results = [_result(score=0.87)]
        ctx = builder.build(results, "query")
        assert ctx.chunks[0].score == pytest.approx(0.87)

    def test_token_budget_limits_chunks(self):
        # Each chunk ~4000 chars → ~1000 tokens; budget is 2500 so 2 chunks max.
        long_text = "legal " * 667  # ~4000 chars
        results = [_result(chunk_id=str(i), text=long_text) for i in range(5)]
        builder = ContextBuilder(_cfg(context_max_tokens=2500, max_context_chunks=8))
        ctx = builder.build(results, "query")
        assert len(ctx.chunks) <= 3  # Stops when budget exceeded.

    def test_metadata_dict_in_context(self):
        builder = ContextBuilder(_cfg())
        ctx = builder.build(_make_results(2), "query")
        assert "estimated_tokens" in ctx.metadata
