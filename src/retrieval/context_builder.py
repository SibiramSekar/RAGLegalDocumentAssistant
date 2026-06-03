"""Context assembly for the retrieval layer.

Takes a ranked list of ``SearchResult`` objects and assembles a
``RetrievalContext`` ready for consumption by the generation layer.

Assembly strategy is driven by ``config.context_builder_strategy``.
Currently only ``"top_k_ranked"`` is implemented.  Registering a new
strategy requires adding an entry to ``STRATEGY_REGISTRY`` without
changing any calling code.

Capacity bounds (all from config):
  - ``max_context_chunks``: maximum number of chunks included.
  - ``context_max_tokens``: approximate token budget (1 token ≈ 4 chars).

Reference: docs/retrieval/33_Context_Building.md
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from src.core.config import AppConfig
from src.retrieval.scorer import SearchResult

logger = logging.getLogger(__name__)

_CHARS_PER_TOKEN = 4


@dataclass
class ContextChunk:
    """A single text chunk included in the assembled context."""

    text: str
    score: float
    source_file: str
    section_name: Optional[str]
    page_number: int
    jurisdiction: str
    document_type: str
    chunk_index: int
    source: str  # "vector" | "keyword" | "hybrid"


@dataclass
class RetrievalContext:
    """The complete retrieval output passed to the generation layer."""

    query: str
    chunks: List[ContextChunk]
    total_chunks: int
    strategy: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def _strategy_top_k_ranked(
    results: List[SearchResult],
    query: str,
    config: AppConfig,
) -> RetrievalContext:
    """Assemble context by taking the top-scoring chunks up to capacity limits.

    Steps (mirroring docs/retrieval/33_Context_Building.md):
      1. Slice to ``max_context_chunks``.
      2. Enforce ``context_max_tokens`` token budget.
      3. Build ``ContextChunk`` objects from each result.
    """
    sliced = results[: config.max_context_chunks]

    token_budget = config.context_max_tokens
    chunks: List[ContextChunk] = []
    tokens_used = 0

    for result in sliced:
        estimated_tokens = len(result.text_content) // _CHARS_PER_TOKEN
        if tokens_used + estimated_tokens > token_budget:
            logger.debug(
                "Token budget reached (%d/%d) — stopping context assembly at %d chunks.",
                tokens_used,
                token_budget,
                len(chunks),
            )
            break

        meta = result.metadata
        chunks.append(
            ContextChunk(
                text=result.text_content,
                score=result.score,
                source_file=meta.get("source_file", ""),
                section_name=meta.get("section_name"),
                page_number=int(meta.get("page_number", 0)),
                jurisdiction=meta.get("jurisdiction", "ALL"),
                document_type=meta.get("document_type", "ALL"),
                chunk_index=int(meta.get("chunk_index", 0)),
                source=result.source,
            )
        )
        tokens_used += estimated_tokens

    logger.debug(
        "Context assembled: %d chunks, ~%d tokens (budget=%d)",
        len(chunks),
        tokens_used,
        token_budget,
    )
    return RetrievalContext(
        query=query,
        chunks=chunks,
        total_chunks=len(chunks),
        strategy="top_k_ranked",
        metadata={"estimated_tokens": tokens_used},
    )


# Registry of context assembly strategies keyed by config string.
STRATEGY_REGISTRY: Dict[
    str, Callable[[List[SearchResult], str, AppConfig], RetrievalContext]
] = {
    "top_k_ranked": _strategy_top_k_ranked,
}


class ContextBuilder:
    """Assembles the final ``RetrievalContext`` from ranked search results.

    Strategy selection is config-driven.  Adding a new strategy requires only
    a new entry in ``STRATEGY_REGISTRY`` — no changes to ``ContextBuilder``
    or its callers.
    """

    def __init__(self, config: AppConfig) -> None:
        strategy = config.context_builder_strategy
        if strategy not in STRATEGY_REGISTRY:
            raise ValueError(
                f"Unknown context_builder_strategy '{strategy}'. "
                f"Available: {list(STRATEGY_REGISTRY.keys())}."
            )
        self._config = config
        self._strategy_fn = STRATEGY_REGISTRY[strategy]

    def build(self, results: List[SearchResult], query: str) -> RetrievalContext:
        """Assemble context from *results* using the configured strategy.

        Args:
            results: Ranked ``SearchResult`` list from ``Ranker``.
            query: Original query string (included in the context for traceability).

        Returns:
            A ``RetrievalContext`` ready for the generation layer.
        """
        return self._strategy_fn(results, query, self._config)
