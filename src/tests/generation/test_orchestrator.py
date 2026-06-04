"""Tests for src/generation/orchestrator.py — GenerationOrchestrator."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.core.config import AppConfig
from src.generation.citations import CitationEngine, CitationEntry
from src.generation.formatter import ResponseFormatter
from src.generation.guardrails import GuardrailResult, GuardrailValidator
from src.generation.orchestrator import GenerationOrchestrator, GenerationResult
from src.generation.prompt_manager import PromptManager
from src.generation.providers.base import BaseLLMProvider, LLMProviderError
from src.retrieval.context_builder import ContextChunk, RetrievalContext
from src.retrieval.service import RetrievalService


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "enable_citations": True,
        "show_document_name": True,
        "show_section_name": True,
        "show_page_number": True,
        "response_format": "markdown",
        "log_queries": False,
        "log_responses": False,
        "log_errors": False,
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


def _make_chunk(text: str = "Legal text.", source_file: str = "doc.pdf") -> ContextChunk:
    return ContextChunk(
        text=text,
        score=0.9,
        source_file=source_file,
        section_name="Section 1",
        page_number=5,
        jurisdiction="EU",
        document_type="Regulation",
        chunk_index=0,
        source="vector",
    )


def _make_context(n_chunks: int = 1, query: str = "What are the obligations?") -> RetrievalContext:
    chunks = [_make_chunk() for _ in range(n_chunks)]
    return RetrievalContext(
        query=query,
        chunks=chunks,
        total_chunks=n_chunks,
        strategy="top_k_ranked",
    )


def _build_orchestrator(
    config: AppConfig,
    context: RetrievalContext | None = None,
    provider_response: str = "Generated legal answer.",
    provider_raises: Exception | None = None,
    guardrail_passes: bool = True,
) -> GenerationOrchestrator:
    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.retrieve.return_value = context or _make_context()

    mock_provider = MagicMock(spec=BaseLLMProvider)
    if provider_raises:
        mock_provider.generate.side_effect = provider_raises
    else:
        mock_provider.generate.return_value = provider_response

    mock_guardrails = MagicMock(spec=GuardrailValidator)
    mock_guardrails.validate.return_value = GuardrailResult(
        passed=guardrail_passes,
        reason="" if guardrail_passes else "No context found.",
    )

    return GenerationOrchestrator(
        config=config,
        retrieval_service=mock_retrieval,
        provider=mock_provider,
        prompt_manager=PromptManager(),
        guardrail_validator=mock_guardrails,
        citation_engine=CitationEngine(config),
        formatter=ResponseFormatter(config),
    )


class TestGenerationOrchestratorHappyPath:
    def test_returns_generation_result(self):
        orch = _build_orchestrator(_cfg())
        result = orch.generate("What are the obligations?")
        assert isinstance(result, GenerationResult)

    def test_answer_contains_llm_response(self):
        orch = _build_orchestrator(_cfg(), provider_response="Processors must notify within 72 hours.")
        result = orch.generate("Notification deadline?")
        assert "Processors must notify within 72 hours." in result.answer

    def test_fallback_not_used_on_success(self):
        orch = _build_orchestrator(_cfg())
        result = orch.generate("query")
        assert result.fallback_used is False

    def test_guardrail_not_triggered_on_success(self):
        orch = _build_orchestrator(_cfg())
        result = orch.generate("query")
        assert result.guardrail_triggered is False

    def test_context_attached_to_result(self):
        ctx = _make_context(n_chunks=3)
        orch = _build_orchestrator(_cfg(), context=ctx)
        result = orch.generate("query")
        assert result.context is ctx

    def test_citations_populated_when_enabled(self):
        orch = _build_orchestrator(_cfg(enable_citations=True))
        result = orch.generate("query")
        assert len(result.citations) > 0

    def test_citations_empty_when_disabled(self):
        orch = _build_orchestrator(_cfg(enable_citations=False))
        result = orch.generate("query")
        assert result.citations == []

    def test_retrieval_called_with_query(self):
        mock_retrieval = MagicMock(spec=RetrievalService)
        mock_retrieval.retrieve.return_value = _make_context()
        mock_provider = MagicMock(spec=BaseLLMProvider)
        mock_provider.generate.return_value = "answer"
        mock_guardrails = MagicMock(spec=GuardrailValidator)
        mock_guardrails.validate.return_value = GuardrailResult(passed=True)
        config = _cfg()
        orch = GenerationOrchestrator(
            config=config,
            retrieval_service=mock_retrieval,
            provider=mock_provider,
            prompt_manager=PromptManager(),
            guardrail_validator=mock_guardrails,
            citation_engine=CitationEngine(config),
            formatter=ResponseFormatter(config),
        )
        orch.generate("specific query text")
        mock_retrieval.retrieve.assert_called_once()
        call_kwargs = mock_retrieval.retrieve.call_args[1]
        assert call_kwargs["query"] == "specific query text"

    def test_citations_come_from_retrieval_metadata(self):
        ctx = _make_context()
        ctx.chunks[0].source_file = "SpecificDoc.pdf"
        orch = _build_orchestrator(_cfg(), context=ctx)
        result = orch.generate("query")
        assert any("SpecificDoc.pdf" in c.document_name for c in result.citations)


class TestGenerationOrchestratorGuardrailFailure:
    def test_guardrail_failure_returns_cannot_answer(self):
        orch = _build_orchestrator(_cfg(), guardrail_passes=False)
        result = orch.generate("query")
        assert "cannot answer" in result.answer.lower()

    def test_guardrail_triggered_flag_set(self):
        orch = _build_orchestrator(_cfg(), guardrail_passes=False)
        result = orch.generate("query")
        assert result.guardrail_triggered is True

    def test_no_citations_on_guardrail_failure(self):
        orch = _build_orchestrator(_cfg(), guardrail_passes=False)
        result = orch.generate("query")
        assert result.citations == []

    def test_fallback_not_used_on_guardrail_failure(self):
        orch = _build_orchestrator(_cfg(), guardrail_passes=False)
        result = orch.generate("query")
        assert result.fallback_used is False


class TestGenerationOrchestratorProviderFailure:
    def test_llm_failure_triggers_fallback(self):
        orch = _build_orchestrator(
            _cfg(),
            provider_raises=LLMProviderError("API timeout"),
        )
        result = orch.generate("query")
        assert result.fallback_used is True

    def test_fallback_response_contains_raw_chunks(self):
        ctx = _make_context()
        ctx.chunks[0].text = "Raw legal source text."
        orch = _build_orchestrator(
            _cfg(),
            context=ctx,
            provider_raises=LLMProviderError("timeout"),
        )
        result = orch.generate("query")
        assert "Raw legal source text." in result.answer

    def test_fallback_no_citations_injected(self):
        orch = _build_orchestrator(
            _cfg(),
            provider_raises=LLMProviderError("timeout"),
        )
        result = orch.generate("query")
        # Citations should not be formatted into the answer on fallback.
        # (The raw chunk list itself serves as the source reference.)
        assert "Sources" not in result.answer


class TestGenerationResult:
    def test_result_has_expected_fields(self):
        ctx = _make_context()
        result = GenerationResult(
            answer="test",
            citations=[],
            context=ctx,
            fallback_used=False,
            guardrail_triggered=False,
        )
        assert result.answer == "test"
        assert result.fallback_used is False
        assert result.guardrail_triggered is False
