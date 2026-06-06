"""RetrievalService — the single public entry point for the retrieval layer.

Future generation modules call ``RetrievalService.retrieve()`` and receive
a ``RetrievalContext``.  They do not interact with any lower-level retrieval
component directly.

Retrieval pipeline (docs/retrieval/30_Retrieval_Pipeline.md):
    1. ``QueryProcessor``  — normalise and validate the query.
    2. ``QueryEmbedder``   — generate query vector.
    3. ``PrefilterBuilder``— construct Atlas filter expression.
    4. ``HybridSearchExecutor`` — run vector (+ optional keyword) search.
    5. ``Ranker``          — threshold filter, sort, optional reranking.
    6. ``ContextBuilder``  — assemble ``RetrievalContext``.

Resilience (docs/retrieval/30_Retrieval_Pipeline.md):
    - Embedding failure  → keyword-only fallback (query_vector=None).
    - Search failure     → ``RetrievalError`` propagated to caller.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.core.config import AppConfig
from src.retrieval.context_builder import ContextBuilder, RetrievalContext
from src.retrieval.embedder import EmbeddingError, QueryEmbedder
from src.retrieval.hybrid_search import HybridSearchExecutor
from src.retrieval.prefilter import PrefilterBuilder, QueryFilter
from src.retrieval.query_processor import QueryProcessor
from src.retrieval.ranking import Ranker
from src.retrieval.repository import RetrievalRepository
from src.storage.mongodb import MongoDBClient

logger = logging.getLogger(__name__)


class RetrievalError(RuntimeError):
    """Raised when the retrieval pipeline fails unrecoverably."""


class RetrievalService:
    """Orchestrates the complete retrieval pipeline.

    Instantiate once and share across the process.  All collaborators are
    created internally from ``config`` so callers need only supply the
    ``AppConfig``.  Individual components can be injected via constructor
    arguments for testing.
    """
    
    def __init__(
        self,
        config: AppConfig,
        query_processor: Optional[QueryProcessor] = None,
        query_embedder: Optional[QueryEmbedder] = None,
        search_executor: Optional[HybridSearchExecutor] = None,
        ranker: Optional[Ranker] = None,
        context_builder: Optional[ContextBuilder] = None,
    ) -> None:
        self._config = config

        db = MongoDBClient.get_database(config)
        repo = RetrievalRepository(db, config)
        collection = repo.chunks_collection

        self._query_processor = query_processor or QueryProcessor(config)
        self._query_embedder = query_embedder or QueryEmbedder(config)
        self._search_executor = search_executor or HybridSearchExecutor(
            collection, config
        )
        self._ranker = ranker or Ranker(config)
        self._context_builder = context_builder or ContextBuilder(config)

    def retrieve(
        self,
        query: str,
        query_filter: Optional[QueryFilter] = None,
        top_k: Optional[int] = None,
    ) -> RetrievalContext:
        """Execute the full retrieval pipeline and return assembled context.

        Args:
            query: Raw natural-language query from the user.
            query_filter: Optional structural metadata constraints.
            top_k: Override for ``config.top_k``; uses config value when None.

        Returns:
            ``RetrievalContext`` ready for the generation layer.

        Raises:
            ValueError: If the query string is empty.
            RetrievalError: If search execution fails unrecoverably.
        """
        if self._config.log_queries:
            logger.info("Retrieval query: %r", query)

        # Step 1: Normalise query.
        processed = self._query_processor.process(query)

        # Step 2: Generate query embedding.
        query_vector = None
        try:
            query_vector = self._query_embedder.embed(processed.text)
        except EmbeddingError as exc:
            logger.warning(
                "Embedding failed — falling back to keyword-only search: %s", exc
            )

        # Step 3: Build pre-filter expression.
        filters = PrefilterBuilder.build(query_filter, self._config)

        # Step 4: Execute search (vector + optional keyword).
        try:
            candidates = self._search_executor.search(
                query_vector=query_vector,
                query_text=processed.text,
                filters=filters,
            )
        except Exception as exc:
            raise RetrievalError(
                f"Search execution failed: {exc}"
            ) from exc

        # Step 5: Rank candidates.
        logger.info("Candidates count: %d", len(candidates))

        ranked = self._ranker.rank(
            results=candidates,
            query=processed.text,
            top_k=top_k,
        )

        logger.info("Ranked count: %d", len(ranked))

        if ranked:
            logger.info(
                "Top ranked score: %.4f",
                ranked[0].score,
            )

# Step 6: Assemble context.
        context = self._context_builder.build(ranked, processed.text)

        logger.info("Context chunks: %d", context.total_chunks)

        logger.info(
            "Retrieval complete: %d chunks assembled (strategy=%s)",
            context.total_chunks,
            context.strategy,
        )
        
        return context
