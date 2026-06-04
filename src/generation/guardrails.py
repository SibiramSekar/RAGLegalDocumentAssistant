"""Guardrail validation for the generation layer.

Guardrails run before the LLM call to prevent hallucinations and
surface structural problems early.  Each guard is a private method;
``validate()`` runs all of them in sequence and short-circuits on the
first failure.

Documented protocols (docs/generation/42_Guardrails.md):
  - If the context is missing, the model cannot be grounded.
  - The fallback phrase is: "I cannot answer this query based on the
    provided library."

Adding a new guard requires only adding a private method and calling
it from ``validate()`` — no changes to callers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from src.retrieval.context_builder import RetrievalContext

logger = logging.getLogger(__name__)

CANNOT_ANSWER_PHRASE = "I cannot answer this query based on the provided library."


@dataclass(frozen=True)
class GuardrailResult:
    """Result of a guardrail validation pass.

    Attributes:
        passed: ``True`` when all checks passed; ``False`` otherwise.
        reason: Human-readable explanation, non-empty only when ``passed=False``.
    """

    passed: bool
    reason: str = ""


class GuardrailValidator:
    """Validates a query + retrieval context before LLM generation.

    Each individual check is independently testable via its private
    method.  ``validate()`` is the public entry point used by the
    orchestrator.
    """

    def validate(self, query: str, context: RetrievalContext) -> GuardrailResult:
        """Run all guardrail checks.

        Args:
            query: The user's raw query string.
            context: The assembled retrieval context.

        Returns:
            A ``GuardrailResult`` indicating pass or fail with a reason.
        """
        result = self._check_query_not_empty(query)
        if not result.passed:
            return result

        result = self._check_context_present(context)
        if not result.passed:
            return result

        return GuardrailResult(passed=True)

    @staticmethod
    def _check_query_not_empty(query: str) -> GuardrailResult:
        if not query or not query.strip():
            logger.warning("Guardrail: empty query rejected.")
            return GuardrailResult(passed=False, reason="Query is empty.")
        return GuardrailResult(passed=True)

    @staticmethod
    def _check_context_present(context: RetrievalContext) -> GuardrailResult:
        if context.total_chunks == 0:
            logger.warning(
                "Guardrail: no context chunks available for query %r.",
                context.query,
            )
            return GuardrailResult(
                passed=False,
                reason="No relevant documents found in the library.",
            )
        return GuardrailResult(passed=True)
