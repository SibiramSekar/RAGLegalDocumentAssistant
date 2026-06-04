"""Retrieval quality metrics for the evaluation subsystem.

Implements the Retrieval Accuracy (Precision / Recall) KPI defined in
docs/evaluation/50_Evaluation_Framework.md.

``RetrievalMetrics``
    Immutable dataclass holding computed metric values for one retrieval result.

``RetrievalMetricsCalculator``
    Stateless calculator.  Accepts a ``RetrievalContext`` (the output of the
    retrieval layer) and an optional list of ground-truth chunk IDs, then
    returns a ``RetrievalMetrics`` instance.

Metrics defined by the documentation:

* **Precision** — fraction of retrieved chunks that are in the ground-truth set.
* **Recall** — fraction of ground-truth chunks that were retrieved.
* **Hit Rate** — 1.0 if at least one retrieved chunk is in the ground-truth
  set, otherwise 0.0.

When ``expected_chunk_ids`` is empty (no ground truth provided), precision,
recall, and hit rate are set to ``None`` to indicate "not computable."
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence

from src.retrieval.context_builder import RetrievalContext

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalMetrics:
    """Computed retrieval quality metrics for a single query evaluation.

    Attributes:
        query: The evaluated query string.
        retrieved_count: Number of chunks the retrieval layer returned.
        precision: Fraction of retrieved chunks that are relevant.
            ``None`` when no ground truth is available.
        recall: Fraction of relevant chunks that were retrieved.
            ``None`` when no ground truth is available.
        hit_rate: 1.0 if any relevant chunk was retrieved, else 0.0.
            ``None`` when no ground truth is available.
    """

    query: str
    retrieved_count: int
    precision: Optional[float]
    recall: Optional[float]
    hit_rate: Optional[float]


class RetrievalMetricsCalculator:
    """Computes retrieval quality metrics from a ``RetrievalContext``.

    This class contains no retrieval logic.  It operates purely on the
    output produced by the retrieval layer.
    """

    def calculate(
        self,
        context: RetrievalContext,
        expected_chunk_ids: Sequence[str],
    ) -> RetrievalMetrics:
        """Compute retrieval metrics for a single query result.

        Args:
            context: The ``RetrievalContext`` returned by the retrieval layer.
            expected_chunk_ids: Ground-truth relevant chunk IDs.  Pass an
                empty sequence when ground truth is unavailable.

        Returns:
            A ``RetrievalMetrics`` instance with computed values.
        """
        retrieved_ids = [chunk.source_file for chunk in context.chunks]
        retrieved_count = len(retrieved_ids)

        if not expected_chunk_ids:
            logger.debug(
                "No ground truth provided for query %r — skipping precision/recall.",
                context.query,
            )
            return RetrievalMetrics(
                query=context.query,
                retrieved_count=retrieved_count,
                precision=None,
                recall=None,
                hit_rate=None,
            )

        expected_set = set(expected_chunk_ids)
        retrieved_set = set(retrieved_ids)
        relevant_retrieved = expected_set & retrieved_set

        precision = len(relevant_retrieved) / retrieved_count if retrieved_count > 0 else 0.0
        recall = len(relevant_retrieved) / len(expected_set)
        hit_rate = 1.0 if relevant_retrieved else 0.0

        logger.debug(
            "Retrieval metrics — query=%r precision=%.3f recall=%.3f hit_rate=%.1f",
            context.query,
            precision,
            recall,
            hit_rate,
        )
        return RetrievalMetrics(
            query=context.query,
            retrieved_count=retrieved_count,
            precision=precision,
            recall=recall,
            hit_rate=hit_rate,
        )
