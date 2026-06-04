"""Generation quality metrics for the evaluation subsystem.

Implements the Response Quality (Faithfulness / Answer Relevance) KPI
defined in docs/evaluation/50_Evaluation_Framework.md.

``GenerationMetrics``
    Immutable dataclass holding computed metric values for one generation result.

``GenerationMetricsCalculator``
    Stateless calculator.  Accepts a ``GenerationResult`` (the output of the
    generation layer) and optional expected keywords, then returns a
    ``GenerationMetrics`` instance.

Metrics defined by the documentation:

* **Grounded** — ``True`` when the answer was generated from retrieved context
  without triggering a guardrail and without falling back to raw chunks.
  The grounding target is 100% (zero hallucinations); guardrail-triggered
  responses are classified as "grounded refusals" rather than hallucinations.

* **Citations Present** — ``True`` when the generation result contains at
  least one structured citation entry.

* **Answer Relevance** — Fraction of expected keywords found in the answer
  (case-insensitive).  ``None`` when no keywords are provided.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence

from src.generation.orchestrator import GenerationResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenerationMetrics:
    """Computed generation quality metrics for a single query evaluation.

    Attributes:
        query: The evaluated query string.
        grounded: ``True`` when the response is grounded (no hallucination path).
        guardrail_triggered: ``True`` when the guardrail fired (grounded refusal).
        fallback_used: ``True`` when the LLM failed and raw chunks were returned.
        citations_present: ``True`` when at least one citation was produced.
        citation_count: Number of citation entries in the result.
        answer_relevance: Fraction of expected keywords found in the answer.
            ``None`` when no expected keywords were provided.
    """

    query: str
    grounded: bool
    guardrail_triggered: bool
    fallback_used: bool
    citations_present: bool
    citation_count: int
    answer_relevance: Optional[float]


class GenerationMetricsCalculator:
    """Computes generation quality metrics from a ``GenerationResult``.

    This class contains no generation logic.  It operates purely on the
    output produced by the generation layer.
    """

    def calculate(
        self,
        result: GenerationResult,
        expected_answer_keywords: Sequence[str],
    ) -> GenerationMetrics:
        """Compute generation metrics for a single query result.

        Args:
            result: The ``GenerationResult`` returned by the generation layer.
            expected_answer_keywords: Keywords the answer should contain.
                Pass an empty sequence when no ground truth is available.

        Returns:
            A ``GenerationMetrics`` instance with computed values.
        """
        query = result.context.query

        grounded = not result.fallback_used
        citations_present = len(result.citations) > 0

        answer_relevance = self._compute_relevance(
            result.answer, expected_answer_keywords
        )

        logger.debug(
            "Generation metrics — query=%r grounded=%s citations=%d relevance=%s",
            query,
            grounded,
            len(result.citations),
            f"{answer_relevance:.3f}" if answer_relevance is not None else "N/A",
        )
        return GenerationMetrics(
            query=query,
            grounded=grounded,
            guardrail_triggered=result.guardrail_triggered,
            fallback_used=result.fallback_used,
            citations_present=citations_present,
            citation_count=len(result.citations),
            answer_relevance=answer_relevance,
        )

    @staticmethod
    def _compute_relevance(answer: str, keywords: Sequence[str]) -> Optional[float]:
        if not keywords:
            return None
        answer_lower = answer.lower()
        matched = sum(1 for kw in keywords if kw.lower() in answer_lower)
        return matched / len(keywords)
