"""Tests for src/retrieval/service.py — RetrievalService integration."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.core.config import AppConfig
from src.retrieval.context_builder import ContextBuilder, ContextChunk, RetrievalContext
from src.retrieval.embedder import EmbeddingError, QueryEmbedder
from src.retrieval.hybrid_search import HybridSearchExecutor
from src.retrieval.prefilter import QueryFilter
from src.retrieval.query_processor import QueryProcessor
from src.retrieval.ranking import Ranker
from src.retrieval.scorer import SearchResult
from src.retrieval.service import RetrievalError, RetrievalService


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "similarity_threshold": 0.0,
        "top_k": 10,
        "max_context_chunks": 8,
        "context_max_tokens": 12000,
        "context_builder_strategy": "top_k_ranked",
        "enable_vector_search": True,
        "enable_keyword_search": True,
        "enable_hybrid_search": True,
        "vector_weight": 0.8,
        "keyword_weight": 0.2,
        "vector_index_name": "vector_index",
        "embedding_dimensions": 1024,
        "enable_reranking": False,
        "log_queries": False,
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


def _sr(chunk_id: str = "c1", score: float = 0.9) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text_content="legal text",
        metadata={
            "jurisdiction": "EU",
            "document_type": "Contract",
            "source_file": "doc.pdf",
            "section_name": "s1",
            "page_number": 1,
            "chunk_index": 0,
        },
        score=score,
        source="vector",
    )


def _mock_service(config: AppConfig, search_results=None, embed_vector=None) -> RetrievalService:
    """Build a RetrievalService with all collaborators mocked."""
    if search_results is None:
        search_results = [_sr()]
    if embed_vector is None:
        embed_vector = [0.1] * 1024

    mock_embedder = MagicMock(spec=QueryEmbedder)
    mock_embedder.embed.return_value = embed_vector

    mock_search = MagicMock(spec=HybridSearchExecutor)
    mock_search.search.return_value = search_results

    ranker = Ranker(config)
    context_builder = ContextBuilder(config)

    with patch("src.retrieval.service.MongoDBClient.get_database") as mock_db:
        mock_db.return_value = MagicMock()
        with patch("src.retrieval.service.RetrievalRepository") as mock_repo_cls:
            mock_repo_cls.return_value.chunks_collection = MagicMock()
            svc = RetrievalService(
                config=config,
                query_processor=QueryProcessor(config),
                query_embedder=mock_embedder,
                search_executor=mock_search,
                ranker=ranker,
                context_builder=context_builder,
            )
    return svc


class TestRetrievalServiceRetrieve:
    def test_returns_retrieval_context(self):
        svc = _mock_service(_cfg())
        ctx = svc.retrieve("What are the obligations?")
        assert isinstance(ctx, RetrievalContext)

    def test_query_preserved_in_context(self):
        svc = _mock_service(_cfg())
        ctx = svc.retrieve("contract obligations")
        assert ctx.query == "contract obligations"

    def test_empty_query_raises_value_error(self):
        svc = _mock_service(_cfg())
        with pytest.raises(ValueError, match="empty"):
            svc.retrieve("")

    def test_whitespace_query_raises_value_error(self):
        svc = _mock_service(_cfg())
        with pytest.raises(ValueError, match="empty"):
            svc.retrieve("   ")

    def test_context_has_chunks_from_search(self):
        svc = _mock_service(_cfg(), search_results=[_sr("a", 0.9), _sr("b", 0.8)])
        ctx = svc.retrieve("obligations")
        assert ctx.total_chunks >= 1

    def test_search_failure_raises_retrieval_error(self):
        config = _cfg()
        mock_embedder = MagicMock(spec=QueryEmbedder)
        mock_embedder.embed.return_value = [0.1] * 1024

        mock_search = MagicMock(spec=HybridSearchExecutor)
        mock_search.search.side_effect = Exception("Atlas down")

        with patch("src.retrieval.service.MongoDBClient.get_database"):
            with patch("src.retrieval.service.RetrievalRepository"):
                svc = RetrievalService(
                    config=config,
                    query_processor=QueryProcessor(config),
                    query_embedder=mock_embedder,
                    search_executor=mock_search,
                    ranker=Ranker(config),
                    context_builder=ContextBuilder(config),
                )
        with pytest.raises(RetrievalError, match="Search execution failed"):
            svc.retrieve("query")

    def test_embedding_failure_falls_back_to_keyword_search(self):
        config = _cfg()
        mock_embedder = MagicMock(spec=QueryEmbedder)
        mock_embedder.embed.side_effect = EmbeddingError("API down")

        mock_search = MagicMock(spec=HybridSearchExecutor)
        mock_search.search.return_value = [_sr("k1", 0.8)]

        with patch("src.retrieval.service.MongoDBClient.get_database"):
            with patch("src.retrieval.service.RetrievalRepository"):
                svc = RetrievalService(
                    config=config,
                    query_processor=QueryProcessor(config),
                    query_embedder=mock_embedder,
                    search_executor=mock_search,
                    ranker=Ranker(config),
                    context_builder=ContextBuilder(config),
                )
        # Should succeed with keyword fallback (query_vector=None).
        ctx = svc.retrieve("contractual duties")
        assert isinstance(ctx, RetrievalContext)
        mock_search.search.assert_called_once()
        call_kwargs = mock_search.search.call_args[1]
        assert call_kwargs["query_vector"] is None

    def test_query_filter_passed_through(self):
        config = _cfg()
        mock_embedder = MagicMock(spec=QueryEmbedder)
        mock_embedder.embed.return_value = [0.1] * 1024

        mock_search = MagicMock(spec=HybridSearchExecutor)
        mock_search.search.return_value = [_sr()]

        with patch("src.retrieval.service.MongoDBClient.get_database"):
            with patch("src.retrieval.service.RetrievalRepository"):
                svc = RetrievalService(
                    config=config,
                    query_processor=QueryProcessor(config),
                    query_embedder=mock_embedder,
                    search_executor=mock_search,
                    ranker=Ranker(config),
                    context_builder=ContextBuilder(config),
                )
        qf = QueryFilter(jurisdiction="EU")
        svc.retrieve("test", query_filter=qf)
        call_kwargs = mock_search.search.call_args[1]
        assert call_kwargs["filters"] == {"metadata.jurisdiction": "EU"}

    def test_top_k_override_accepted(self):
        config = _cfg(similarity_threshold=0.0)
        results = [_sr(str(i), 0.9) for i in range(10)]
        svc = _mock_service(config, search_results=results)
        ctx = svc.retrieve("query", top_k=3)
        assert ctx.total_chunks <= 3

    def test_retrieval_error_is_runtime_error(self):
        assert issubclass(RetrievalError, RuntimeError)
