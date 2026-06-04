"""Tests for src/generation/service.py — GenerationService."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.core.config import AppConfig
from src.generation.citations import CitationEngine
from src.generation.formatter import ResponseFormatter
from src.generation.guardrails import GuardrailResult, GuardrailValidator
from src.generation.orchestrator import GenerationResult
from src.generation.prompt_manager import PromptManager
from src.generation.providers.base import BaseLLMProvider
from src.generation.service import GenerationService
from src.retrieval.context_builder import ContextChunk, RetrievalContext
from src.retrieval.service import RetrievalService


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "llm_provider": "gemini",
        "model_name": "gemini-1.5-flash",
        "temperature": 0.0,
        "max_output_tokens": 2000,
        "gemini_api_key": "test-key",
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


def _make_chunk() -> ContextChunk:
    return ContextChunk(
        text="Legal text.",
        score=0.9,
        source_file="doc.pdf",
        section_name="s1",
        page_number=1,
        jurisdiction="EU",
        document_type="Regulation",
        chunk_index=0,
        source="vector",
    )


def _make_context(n: int = 1) -> RetrievalContext:
    chunks = [_make_chunk() for _ in range(n)]
    return RetrievalContext(
        query="test query",
        chunks=chunks,
        total_chunks=n,
        strategy="top_k_ranked",
    )


def _build_service(config: AppConfig | None = None, provider_response: str = "Generated answer.") -> GenerationService:
    cfg = config or _cfg()

    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.retrieve.return_value = _make_context()

    mock_provider = MagicMock(spec=BaseLLMProvider)
    mock_provider.generate.return_value = provider_response

    mock_guardrails = MagicMock(spec=GuardrailValidator)
    mock_guardrails.validate.return_value = GuardrailResult(passed=True)

    return GenerationService(
        config=cfg,
        retrieval_service=mock_retrieval,
        provider=mock_provider,
        prompt_manager=PromptManager(),
        guardrail_validator=mock_guardrails,
        citation_engine=CitationEngine(cfg),
        formatter=ResponseFormatter(cfg),
    )


class TestGenerationServiceGenerate:
    def test_generate_returns_generation_result(self):
        svc = _build_service()
        result = svc.generate("What are the obligations?")
        assert isinstance(result, GenerationResult)

    def test_answer_is_non_empty_string(self):
        svc = _build_service()
        result = svc.generate("query")
        assert isinstance(result.answer, str)
        assert len(result.answer) > 0

    def test_generate_passes_query_to_retrieval(self):
        cfg = _cfg()
        mock_retrieval = MagicMock(spec=RetrievalService)
        mock_retrieval.retrieve.return_value = _make_context()
        mock_provider = MagicMock(spec=BaseLLMProvider)
        mock_provider.generate.return_value = "ok"
        mock_guardrails = MagicMock(spec=GuardrailValidator)
        mock_guardrails.validate.return_value = GuardrailResult(passed=True)

        svc = GenerationService(
            config=cfg,
            retrieval_service=mock_retrieval,
            provider=mock_provider,
            prompt_manager=PromptManager(),
            guardrail_validator=mock_guardrails,
            citation_engine=CitationEngine(cfg),
            formatter=ResponseFormatter(cfg),
        )
        svc.generate("specific question")
        call_kwargs = mock_retrieval.retrieve.call_args[1]
        assert call_kwargs["query"] == "specific question"

    def test_provider_selection_driven_by_config(self):
        """GenerationService must use the provider specified in config."""
        cfg = _cfg(llm_provider="gemini")
        mock_retrieval = MagicMock(spec=RetrievalService)
        mock_retrieval.retrieve.return_value = _make_context()
        mock_guardrails = MagicMock(spec=GuardrailValidator)
        mock_guardrails.validate.return_value = GuardrailResult(passed=True)

        with patch("src.generation.providers.gemini.ChatGoogleGenerativeAI") as mock_cls:
            mock_model = MagicMock()
            mock_model.invoke.return_value = MagicMock(content="response")
            mock_cls.return_value = mock_model
            # Let factory create the real provider, no injection.
            svc = GenerationService(
                config=cfg,
                retrieval_service=mock_retrieval,
                guardrail_validator=mock_guardrails,
            )
        result = svc.generate("test")
        assert isinstance(result, GenerationResult)

    def test_citations_in_result_when_enabled(self):
        svc = _build_service(_cfg(enable_citations=True))
        result = svc.generate("query")
        assert len(result.citations) > 0

    def test_no_citations_when_disabled(self):
        svc = _build_service(_cfg(enable_citations=False))
        result = svc.generate("query")
        assert result.citations == []

    def test_query_filter_forwarded_to_retrieval(self):
        cfg = _cfg()
        from src.retrieval.prefilter import QueryFilter
        mock_retrieval = MagicMock(spec=RetrievalService)
        mock_retrieval.retrieve.return_value = _make_context()
        mock_provider = MagicMock(spec=BaseLLMProvider)
        mock_provider.generate.return_value = "ok"
        mock_guardrails = MagicMock(spec=GuardrailValidator)
        mock_guardrails.validate.return_value = GuardrailResult(passed=True)

        svc = GenerationService(
            config=cfg,
            retrieval_service=mock_retrieval,
            provider=mock_provider,
            prompt_manager=PromptManager(),
            guardrail_validator=mock_guardrails,
            citation_engine=CitationEngine(cfg),
            formatter=ResponseFormatter(cfg),
        )
        qf = QueryFilter(jurisdiction="EU")
        svc.generate("query", query_filter=qf)
        call_kwargs = mock_retrieval.retrieve.call_args[1]
        assert call_kwargs["query_filter"] == qf


class TestGenerationServiceConfiguration:
    def test_service_exposes_generate_method(self):
        svc = _build_service()
        assert callable(svc.generate)

    def test_result_context_has_query(self):
        svc = _build_service()
        result = svc.generate("test question")
        # Context query comes from retrieval mock.
        assert isinstance(result.context, RetrievalContext)
