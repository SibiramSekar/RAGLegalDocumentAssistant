"""Tests for src/retrieval/embedder.py"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.core.config import AppConfig
from src.retrieval.embedder import EmbeddingError, QueryEmbedder


def _cfg(dimensions: int = 1024, provider: str = "voyage") -> AppConfig:
    return AppConfig(embedding_provider=provider, embedding_dimensions=dimensions)


def _mock_generator(dim: int = 1024) -> MagicMock:
    """Return a mock EmbeddingGenerator whose embed_query returns a vector."""
    mock = MagicMock()
    mock.embed_query.return_value = [0.5] * dim
    return mock


class TestQueryEmbedderEmbed:
    def test_returns_list_of_floats(self):
        mock_gen = _mock_generator(1024)
        embedder = QueryEmbedder(_cfg(1024), embedder=mock_gen)
        result = embedder.embed("What is the obligation?")
        assert isinstance(result, list)
        assert all(isinstance(v, float) for v in result)

    def test_returns_correct_dimension(self):
        mock_gen = _mock_generator(1024)
        embedder = QueryEmbedder(_cfg(1024), embedder=mock_gen)
        result = embedder.embed("legal query")
        assert len(result) == 1024

    def test_embed_query_called_once(self):
        mock_gen = _mock_generator(1024)
        embedder = QueryEmbedder(_cfg(1024), embedder=mock_gen)
        embedder.embed("test")
        mock_gen.embed_query.assert_called_once_with("test")

    def test_embedding_error_on_provider_failure(self):
        mock_gen = MagicMock()
        mock_gen.embed_query.side_effect = RuntimeError("API timeout")
        embedder = QueryEmbedder(_cfg(), embedder=mock_gen)
        with pytest.raises(EmbeddingError, match="Query embedding failed"):
            embedder.embed("failing query")

    def test_embedding_error_is_runtime_error(self):
        assert issubclass(EmbeddingError, RuntimeError)

    def test_embedding_error_wraps_cause(self):
        cause = RuntimeError("network error")
        mock_gen = MagicMock()
        mock_gen.embed_query.side_effect = cause
        embedder = QueryEmbedder(_cfg(), embedder=mock_gen)
        with pytest.raises(EmbeddingError) as exc_info:
            embedder.embed("query")
        # EmbeddingGenerator wraps the original into RuntimeError first;
        # QueryEmbedder then wraps that RuntimeError into EmbeddingError.
        assert exc_info.value.__cause__ is not None
        assert "network error" in str(exc_info.value)


class TestQueryEmbedderProviderDelegation:
    def test_voyage_provider_accepted(self):
        mock_gen = _mock_generator(1024)
        embedder = QueryEmbedder(_cfg(provider="voyage"), embedder=mock_gen)
        result = embedder.embed("legal text")
        assert len(result) == 1024

    def test_openai_provider_accepted(self):
        mock_gen = _mock_generator(1536)
        embedder = QueryEmbedder(
            _cfg(dimensions=1536, provider="openai"), embedder=mock_gen
        )
        result = embedder.embed("legal text")
        assert len(result) == 1536

    def test_cohere_provider_accepted(self):
        mock_gen = _mock_generator(1024)
        embedder = QueryEmbedder(
            _cfg(provider="cohere"), embedder=mock_gen
        )
        result = embedder.embed("legal text")
        assert len(result) == 1024
