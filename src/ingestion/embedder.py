from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List

from src.core.config import AppConfig

logger = logging.getLogger(__name__)


def _build_voyage_embedder(config: AppConfig) -> Any:
    from langchain_voyageai import VoyageAIEmbeddings
    return VoyageAIEmbeddings(
        model=config.embedding_model,
        voyage_api_key=config.voyage_api_key,
    )


def _build_openai_embedder(config: AppConfig) -> Any:
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(
        model=config.embedding_model,
        openai_api_key=config.openai_api_key,
    )


def _build_cohere_embedder(config: AppConfig) -> Any:
    from langchain_cohere import CohereEmbeddings
    return CohereEmbeddings(
        model=config.embedding_model,
        cohere_api_key=config.cohere_api_key,
    )


PROVIDER_REGISTRY: Dict[str, Callable[[AppConfig], Any]] = {
    "voyage": _build_voyage_embedder,
    "openai": _build_openai_embedder,
    "cohere": _build_cohere_embedder,
}


class EmbeddingGenerator:
    def __init__(self, config: AppConfig, embedder: Any = None) -> None:
        provider = config.embedding_provider
        if embedder is None and provider not in PROVIDER_REGISTRY:
            raise ValueError(
                f"Unknown embedding provider '{provider}'. "
                f"Supported providers: {list(PROVIDER_REGISTRY.keys())}. "
                "Add a new entry to PROVIDER_REGISTRY in embedder.py to support it."
            )
        self._config = config
        self._embedder = embedder
        self._provider = provider

    def embed(self, chunks: List[str]) -> List[List[float]]:
        if not chunks:
            return []

        client = self._get_client()
        batch_size = self._config.embedding_batch_size
        expected_dim = self._config.embedding_dimensions
        all_vectors: List[List[float]] = []

        total_batches = (len(chunks) + batch_size - 1) // batch_size
        logger.info(
            "Embedding %d chunks in %d batch(es) via %s/%s",
            len(chunks), total_batches,
            self._config.embedding_provider, self._config.embedding_model,
        )

        for batch_num, start in enumerate(range(0, len(chunks), batch_size), 1):
            batch = chunks[start: start + batch_size]
            logger.debug("Batch %d/%d: embedding %d texts", batch_num, total_batches, len(batch))
            try:
                vectors: List[List[float]] = client.embed_documents(batch)
            except Exception as exc:
                raise RuntimeError(
                    f"Embedding API call failed on batch {batch_num}/{total_batches}: {exc}"
                ) from exc
            self._validate_dimensions(vectors, expected_dim, batch_num)
            all_vectors.extend(vectors)

        logger.info("Embedding complete: %d vectors generated", len(all_vectors))
        return all_vectors

    def embed_query(self, text: str) -> List[float]:
        client = self._get_client()
        try:
            vector: List[float] = client.embed_query(text)
        except Exception as exc:
            raise RuntimeError(f"Query embedding failed: {exc}") from exc
        self._validate_dimensions([vector], self._config.embedding_dimensions, batch_num=0)
        return vector

    def _get_client(self) -> Any:
        if self._embedder is None:
            factory = PROVIDER_REGISTRY[self._provider]
            logger.info(
                "Initialising embedding client: provider=%s model=%s",
                self._provider, self._config.embedding_model,
            )
            self._embedder = factory(self._config)
        return self._embedder

    def _validate_dimensions(
        self,
        vectors: List[List[float]],
        expected_dim: int,
        batch_num: int,
    ) -> None:
        for i, vec in enumerate(vectors):
            actual = len(vec)
            if actual != expected_dim:
                raise ValueError(
                    f"Dimension mismatch in batch {batch_num}, vector {i}: "
                    f"expected {expected_dim} dimensions but got {actual}. "
                    f"Check 'embedding_model' and 'embedding_dimensions' in config.json."
                )
