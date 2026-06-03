"""Score utility functions for the retrieval layer.

Pure, stateless functions that normalise scores and fuse ranked lists.
Keeping these separate from ``ranking.py`` and ``hybrid_search.py``
makes them independently testable and replaceable.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# Exported here so other modules import from a single place.
from dataclasses import dataclass


@dataclass
class SearchResult:
    """A single candidate chunk returned by a search executor.

    ``source`` identifies which search path produced the result:
    ``"vector"`` for Atlas Vector Search, ``"keyword"`` for Atlas Text Search.
    """

    chunk_id: str
    text_content: str
    metadata: Dict[str, Any]
    score: float
    source: str  # "vector" | "keyword"


def normalize_scores(results: List[SearchResult]) -> List[SearchResult]:
    """Return a copy of *results* with scores rescaled to ``[0, 1]``.

    Uses min-max normalisation within the provided list.  If all scores are
    identical the function returns the list unchanged (no division by zero).
    """
    if not results:
        return []

    scores = [r.score for r in results]
    min_s, max_s = min(scores), max(scores)

    if max_s == min_s:
        return list(results)

    span = max_s - min_s
    return [
        SearchResult(
            chunk_id=r.chunk_id,
            text_content=r.text_content,
            metadata=r.metadata,
            score=(r.score - min_s) / span,
            source=r.source,
        )
        for r in results
    ]


def reciprocal_rank_fusion(
    vector_results: List[SearchResult],
    keyword_results: List[SearchResult],
    vector_weight: float,
    keyword_weight: float,
    rrf_k: int = 60,
) -> List[SearchResult]:
    """Fuse two ranked lists using weighted Reciprocal Rank Fusion (RRF).

    Each result's RRF score is ``weight / (rank + rrf_k)``.  Results that
    appear in both lists receive contributions from both.  Deduplication is
    performed on ``chunk_id``; the entry with the higher fused score wins.

    Args:
        vector_results: Ordered list from Atlas Vector Search (best first).
        keyword_results: Ordered list from Atlas Text Search (best first).
        vector_weight: Multiplier applied to the vector RRF contribution.
        keyword_weight: Multiplier applied to the keyword RRF contribution.
        rrf_k: Smoothing constant (default 60 per standard RRF literature).

    Returns:
        Merged list ordered by descending fused score.
    """
    fused: Dict[str, SearchResult] = {}
    fused_scores: Dict[str, float] = {}

    for rank, result in enumerate(vector_results, start=1):
        contribution = vector_weight / (rank + rrf_k)
        cid = result.chunk_id
        fused_scores[cid] = fused_scores.get(cid, 0.0) + contribution
        if cid not in fused:
            fused[cid] = result

    for rank, result in enumerate(keyword_results, start=1):
        contribution = keyword_weight / (rank + rrf_k)
        cid = result.chunk_id
        fused_scores[cid] = fused_scores.get(cid, 0.0) + contribution
        if cid not in fused:
            fused[cid] = SearchResult(
                chunk_id=result.chunk_id,
                text_content=result.text_content,
                metadata=result.metadata,
                score=result.score,
                source=result.source,
            )

    merged = [
        SearchResult(
            chunk_id=cid,
            text_content=fused[cid].text_content,
            metadata=fused[cid].metadata,
            score=fused_scores[cid],
            source="hybrid",
        )
        for cid in fused_scores
    ]
    merged.sort(key=lambda r: r.score, reverse=True)
    logger.debug(
        "RRF fusion: %d vector + %d keyword → %d merged",
        len(vector_results),
        len(keyword_results),
        len(merged),
    )
    return merged
