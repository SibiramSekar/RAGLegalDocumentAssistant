"""GenerationService — the single public entry point for the generation layer.

Callers instantiate ``GenerationService`` with an ``AppConfig`` and call
``generate()``.  All internal collaborators (provider, prompt manager,
guardrails, citation engine, formatter, orchestrator) are built
internally and are not exposed to callers.

Individual components can be injected via constructor arguments for
testing, exactly mirroring the pattern of ``RetrievalService``.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.core.config import AppConfig
from src.generation.citations import CitationEngine
from src.generation.formatter import ResponseFormatter
from src.generation.guardrails import GuardrailValidator
from src.generation.orchestrator import GenerationOrchestrator, GenerationResult
from src.generation.prompt_manager import PromptManager
from src.generation.providers.base import BaseLLMProvider
from src.generation.providers.factory import ProviderFactory
from src.retrieval.prefilter import QueryFilter
from src.retrieval.service import RetrievalService

logger = logging.getLogger(__name__)


class GenerationService:
    """Facade for the generation subsystem.

    Instantiate once and share across the process.  All collaborators
    are constructed from ``config`` unless injected explicitly.

    Args:
        config: Application configuration.
        retrieval_service: Retrieval layer entry point.  **Required** —
            the generation layer does not construct its own retrieval
            service to avoid duplicating retrieval logic.
        provider: LLM provider override (useful for testing).
        prompt_manager: Prompt assembly override.
        guardrail_validator: Guardrail validator override.
        citation_engine: Citation engine override.
        formatter: Response formatter override.
    """

    def __init__(
        self,
        config: AppConfig,
        retrieval_service: RetrievalService,
        provider: Optional[BaseLLMProvider] = None,
        prompt_manager: Optional[PromptManager] = None,
        guardrail_validator: Optional[GuardrailValidator] = None,
        citation_engine: Optional[CitationEngine] = None,
        formatter: Optional[ResponseFormatter] = None,
    ) -> None:
        self._config = config

        _provider = provider or ProviderFactory.create(config)
        _prompt_manager = prompt_manager or PromptManager()
        _guardrail_validator = guardrail_validator or GuardrailValidator()
        _citation_engine = citation_engine or CitationEngine(config)
        _formatter = formatter or ResponseFormatter(config)

        self._orchestrator = GenerationOrchestrator(
            config=config,
            retrieval_service=retrieval_service,
            provider=_provider,
            prompt_manager=_prompt_manager,
            guardrail_validator=_guardrail_validator,
            citation_engine=_citation_engine,
            formatter=_formatter,
        )

        logger.info(
            "GenerationService ready: provider=%s model=%s",
            config.llm_provider,
            config.model_name,
        )

    def generate(
        self,
        query: str,
        query_filter: Optional[QueryFilter] = None,
    ) -> GenerationResult:
        """Generate a grounded, cited response for *query*.

        Args:
            query: The raw user question.
            query_filter: Optional metadata filter forwarded to the
                retrieval layer (jurisdiction, document type, etc.).

        Returns:
            A ``GenerationResult`` with the answer and citation data.
        """
        return self._orchestrator.generate(query=query, query_filter=query_filter)
