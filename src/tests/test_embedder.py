from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.core.config import AppConfig
from src.ingestion.embedder import PROVIDER_REGISTRY, EmbeddingGenerator


def _cfg(
    provider: str = "voyage",
    model: str = "voyage-law-2",
    dimensions: int = 1024,
    batch_size: int = 128,
) -> AppConfig:
    return AppConfig(
        embedding_provider=provider,
        embedding_model=model,
        embedding_dimensions=dimensions,
        embedding_batch_size=batch_size,
    )


def _mock_embedder(dim: int = 1024) -> MagicMock:
    mock = MagicMock()
    mock.embed_documents.side_effect = lambda texts: [[float(i) / dim] * dim for i in range(len(texts))]
    mock.embed_query.side_effect = lambda text: [0.5] * dim
    return mock


class TestProviderRegistry:
    def test_voyage_in_registry(self):
        assert "voyage" in PROVIDER_REGISTRY

    def test_openai_in_registry(self):
        assert "openai" in PROVIDER_REGISTRY

    def test_cohere_in_registry(self):
        assert "cohere" in PROVIDER_REGISTRY

    def test_registry_values_are_callable(self):
        for key, factory in PROVIDER_REGISTRY.items():
            assert callable(factory)


class TestEmbeddingGeneratorConstruction:
    def test_constructs_with_valid_provider(self):
        gen = EmbeddingGenerator(_cfg("voyage"), embedder=_mock_embedder())
        assert gen is not None

    def test_unknown_provider_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown embedding provider"):
            EmbeddingGenerator(_cfg(provider="nonexistent_provider"))

    def test_injected_embedder_bypasses_registry(self):
        mock = _mock_embedder()
        gen = EmbeddingGenerator(_cfg(provider="openai"), embedder=mock)
        assert gen is not None


class TestEmbed:
    def test_returns_list_of_vectors(self):
        mock = _mock_embedder(dim=1024)
        gen = EmbeddingGenerator(_cfg(dimensions=1024), embedder=mock)
        chunks = ["text one", "text two", "text three"]
        vectors = gen.embed(chunks)
        assert isinstance(vectors, list)
        assert len(vectors) == 3

    def test_each_vector_has_correct_dimension(self):
        mock = _mock_embedder(dim=1024)
        gen = EmbeddingGenerator(_cfg(dimensions=1024), embedder=mock)
        vectors = gen.embed(["chunk a", "chunk b"])
        for v in vectors:
            assert len(v) == 1024

    def test_empty_input_returns_empty_list(self):
        mock = _mock_embedder()
        gen = EmbeddingGenerator(_cfg(), embedder=mock)
        result = gen.embed([])
        assert result == []
        mock.embed_documents.assert_not_called()

    def test_batching_respects_batch_size(self):
        mock = _mock_embedder(dim=1024)
        gen = EmbeddingGenerator(_cfg(batch_size=2, dimensions=1024), embedder=mock)
        gen.embed(["a", "b", "c", "d", "e"])
        assert mock.embed_documents.call_count == 3

    def test_single_chunk_produces_one_vector(self):
        mock = _mock_embedder(dim=1024)
        gen = EmbeddingGenerator(_cfg(dimensions=1024), embedder=mock)
        vectors = gen.embed(["single chunk"])
        assert len(vectors) == 1
        assert len(vectors[0]) == 1024

    def test_api_failure_raises_runtime_error(self):
        mock = MagicMock()
        mock.embed_documents.side_effect = Exception("API timeout")
        gen = EmbeddingGenerator(_cfg(), embedder=mock)
        with pytest.raises(RuntimeError, match="Embedding API call failed"):
            gen.embed(["some text"])


class TestDimensionValidation:
    def test_correct_dimensions_pass_validation(self):
        mock = _mock_embedder(dim=1024)
        gen = EmbeddingGenerator(_cfg(dimensions=1024), embedder=mock)
        gen.embed(["text"])

    def test_wrong_dimensions_raise_value_error(self):
        bad_mock = MagicMock()
        bad_mock.embed_documents.return_value = [[0.1] * 512]
        gen = EmbeddingGenerator(_cfg(dimensions=1024), embedder=bad_mock)
        with pytest.raises(ValueError, match="Dimension mismatch"):
            gen.embed(["some text"])

    def test_error_message_includes_expected_and_actual(self):
        bad_mock = MagicMock()
        bad_mock.embed_documents.return_value = [[0.1] * 256]
        gen = EmbeddingGenerator(_cfg(dimensions=1024), embedder=bad_mock)
        with pytest.raises(ValueError) as exc_info:
            gen.embed(["text"])
        assert "1024" in str(exc_info.value)
        assert "256" in str(exc_info.value)


class TestEmbedQuery:
    def test_returns_single_vector(self):
        mock = _mock_embedder(dim=1024)
        gen = EmbeddingGenerator(_cfg(dimensions=1024), embedder=mock)
        vector = gen.embed_query("What is the governing law?")
        assert isinstance(vector, list)
        assert len(vector) == 1024

    def test_query_api_failure_raises_runtime_error(self):
        mock = MagicMock()
        mock.embed_query.side_effect = Exception("Network error")
        gen = EmbeddingGenerator(_cfg(), embedder=mock)
        with pytest.raises(RuntimeError, match="Query embedding failed"):
            gen.embed_query("query text")


class TestProviderSwap:
    def test_openai_provider_config_accepted(self):
        cfg = _cfg(provider="openai", model="text-embedding-3-small", dimensions=1536)
        mock = _mock_embedder(dim=1536)
        gen = EmbeddingGenerator(cfg, embedder=mock)
        vectors = gen.embed(["legal text"])
        assert len(vectors[0]) == 1536

    def test_cohere_provider_config_accepted(self):
        cfg = _cfg(provider="cohere", model="embed-english-v3.0", dimensions=1024)
        mock = _mock_embedder(dim=1024)
        gen = EmbeddingGenerator(cfg, embedder=mock)
        vectors = gen.embed(["legal text"])
        assert len(vectors[0]) == 1024
