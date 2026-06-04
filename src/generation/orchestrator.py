"""Generation orchestrator — coordinates the full generation pipeline.

The orchestrator owns the pipeline sequence and failure handling but
contains no business logic itself.  All decisions are delegated to
injected collaborators.

Pipeline (docs/generation/40–43):
    query + optional filter
      → RetrievalService.retrieve()
      → GuardrailValidator.validate()
      → PromptManager.assemble()
      → BaseLLMProvider.generate()
      → CitationEngine.build_citations()
      → ResponseFormatter.format()
      → GenerationResult

Failure handling (docs/generation/42_Guardrails.md):
    - Guardrail failure  → returns the cannot-answer phrase directly.
    - LLM provider error → falls back to raw retrieved text chunks so
                           the user can manually scan source segments.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from src.core.config import AppConfig
from src.generation.citations import CitationEngine, CitationEntry
from src.generation.formatter import ResponseFormatter
from src.generation.guardrails import CANNOT_ANSWER_PHRASE, GuardrailValidator
from src.generation.prompt_manager import PromptManager
from src.generation.providers.base import BaseLLMProvider, LLMProviderError
from src.retrieval.context_builder import RetrievalContext
from src.retrieval.prefilter import QueryFilter
from src.retrieval.service import RetrievalService

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """The final output of the generation pipeline.

    Attributes:
        answer: The user-facing response string.
        citations: Structured citation entries (empty when citations disabled).
        context: The ``RetrievalContext`` that grounded the answer.
        fallback_used: ``True`` when the LLM call failed and raw chunks
            were returned instead.
        guardrail_triggered: ``True`` when a guardrail check failed.
    """

    answer: str
    citations: List[CitationEntry]
    context: RetrievalContext
    fallback_used: bool = False
    guardrail_triggered: bool = False
    metadata: dict = field(default_factory=dict)


class GenerationOrchestrator:
    """Coordinates the complete generation pipeline.

    Args:
        config: Application configuration.
        retrieval_service: The retrieval layer entry point.
        provider: LLM provider instance.
        prompt_manager: Assembles prompts from retrieval context.
        guardrail_validator: Pre-generation safety checks.
        citation_engine: Builds citation entries from chunk metadata.
        formatter: Post-processes the raw LLM response.
    """

    def __init__(
        self,
        config: AppConfig,
        retrieval_service: RetrievalService,
        provider: BaseLLMProvider,
        prompt_manager: PromptManager,
        guardrail_validator: GuardrailValidator,
        citation_engine: CitationEngine,
        formatter: ResponseFormatter,
    ) -> None:
        self._config = config
        self._retrieval = retrieval_service
        self._provider = provider
        self._prompt_manager = prompt_manager
        self._guardrails = guardrail_validator
        self._citation_engine = citation_engine
        self._formatter = formatter

    def generate(
        self,
        query: str,
        query_filter: Optional[QueryFilter] = None,
    ) -> GenerationResult:
        """Execute the full generation pipeline for *query*.

        Args:
            query: The raw user question.
            query_filter: Optional structural metadata filter forwarded
                to the retrieval layer.

        Returns:
            A ``GenerationResult`` containing the answer and supporting data.
        """
        if self._config.log_queries:
            logger.info("Generation query: %r", query)

        # Step 1: Retrieve context.
        context = self._retrieval.retrieve(query=query, query_filter=query_filter)

        # Step 2: Validate with guardrails.
        guard_result = self._guardrails.validate(query=query, context=context)
        if not guard_result.passed:
            logger.info(
                "Guardrail triggered: %s",
                guard_result.reason,
            )
            return GenerationResult(
                answer=CANNOT_ANSWER_PHRASE,
                citations=[],
                context=context,
                fallback_used=False,
                guardrail_triggered=True,
                metadata={"guardrail_reason": guard_result.reason},
            )

        # Step 3: Assemble prompt.
        prompt = self._prompt_manager.assemble(context)

        # Step 4: Call LLM with fallback.
        raw_response, fallback_used = self._call_provider_with_fallback(
            prompt=prompt,
            context=context,
        )

        # Step 5: Build citations.
        citations = self._citation_engine.build_citations(context)

        # Step 6: Format response.
        final_answer = self._formatter.format(
            raw_response=raw_response,
            citations=citations if not fallback_used else [],
        )

        if self._config.log_responses:
            logger.info(
                "Generation complete: %d chars, fallback=%s",
                len(final_answer),
                fallback_used,
            )

        return GenerationResult(
            answer=final_answer,
            citations=citations,
            context=context,
            fallback_used=fallback_used,
        )

    def _call_provider_with_fallback(
        self,
        prompt: str,
        context: RetrievalContext,
    ) -> tuple[str, bool]:
        """Attempt LLM generation; fall back to raw chunks on failure.

        Returns:
            A tuple of ``(response_text, fallback_used)``.
        """
        try:
            response = self._provider.generate(prompt)
            return response, False
        except LLMProviderError as exc:
            if self._config.log_errors:
                logger.error(
                    "LLM provider failure — activating raw-chunk fallback: %s", exc
                )
            fallback_text = self._render_fallback(context)
            return fallback_text, True

    @staticmethod
    def _render_fallback(context: RetrievalContext) -> str:
        """Serialize retrieved chunks as plain text for manual scanning.

        Per docs/generation/42_Guardrails.md: when the LLM API times out
        the pipeline outputs the raw retrieved text chunks so the user
        can manually scan the source segments.
        """
        if not context.chunks:
            return CANNOT_ANSWER_PHRASE

        lines = [
            "⚠️ Generation failed. Showing raw retrieved source segments:\n"
        ]
        for i, chunk in enumerate(context.chunks, start=1):
            header = f"[{i}] {chunk.source_file}"
            if chunk.section_name:
                header += f" — {chunk.section_name}"
            if chunk.page_number:
                header += f" (p. {chunk.page_number})"
            lines.append(f"\n{header}\n{chunk.text}")

        return "\n".join(lines)
