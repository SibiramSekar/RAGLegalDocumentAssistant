"""Query embedding for the retrieval layer.

Delegates to the ingestion-layer ``EmbeddingGenerator`` so that query
embeddings use the identical provider, model, and dimension settings that
were used during document ingestion.  Provider selection is entirely
config-driven via ``PROVIDER_REGISTRY`` in ``src/ingestion/embedder.py``.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from src.core.config import AppConfig
from src.ingestion.embedder import EmbeddingGenerator

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """Raised when query embedding fails."""


class QueryEmbedder:
    """Generates a single query vector using the configured embedding provider.

    Wraps ``EmbeddingGenerator.embed_query()`` with retrieval-specific error
    handling so the ``RetrievalService`` can implement fallback behaviour
    without depending on ingestion internals.
    """

    def __init__(self, config: AppConfig, embedder: Optional[Any] = None) -> None:
        self._config = config
        self._generator = EmbeddingGenerator(config, embedder=embedder)

    def embed(self, text: str) -> List[float]:
        """Return a query embedding vector for *text*.

        Raises:
            EmbeddingError: On any provider-side failure so callers can
                implement a fallback path without catching broad exceptions.
        """
        try:
            vector = self._generator.embed_query(text)
        except Exception as exc:
            raise EmbeddingError(
                f"Query embedding failed for provider "
                f"'{self._config.embedding_provider}': {exc}"
            ) from exc

        logger.debug(
            "Query embedded: dim=%d provider=%s model=%s",
            len(vector),
            self._config.embedding_provider,
            self._config.embedding_model,
        )
        return vector
