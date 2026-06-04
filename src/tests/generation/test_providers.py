"""Tests for src/generation/providers/ — factory, base, gemini, openai."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.core.config import AppConfig
from src.generation.providers.base import BaseLLMProvider, LLMProviderError
from src.generation.providers.factory import ProviderFactory


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "llm_provider": "gemini",
        "model_name": "gemini-1.5-flash",
        "temperature": 0.0,
        "max_output_tokens": 2000,
        "gemini_api_key": "test-key",
        "openai_api_key": "test-key",
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


class TestProviderFactory:
    def test_supported_providers_not_empty(self):
        supported = ProviderFactory.supported_providers()
        assert len(supported) > 0

    def test_gemini_in_supported(self):
        assert "gemini" in ProviderFactory.supported_providers()

    def test_openai_in_supported(self):
        assert "openai" in ProviderFactory.supported_providers()

    def test_unknown_provider_raises_value_error(self):
        cfg = _cfg(llm_provider="unknown_provider")
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            ProviderFactory.create(cfg)

    def test_factory_creates_gemini_provider(self):
        cfg = _cfg(llm_provider="gemini")
        with patch("src.generation.providers.gemini.ChatGoogleGenerativeAI") as mock_cls:
            mock_cls.return_value = MagicMock()
            provider = ProviderFactory.create(cfg)
        from src.generation.providers.gemini import GeminiProvider
        assert isinstance(provider, GeminiProvider)

    def test_factory_creates_openai_provider(self):
        cfg = _cfg(llm_provider="openai")
        with patch("src.generation.providers.openai.ChatOpenAI") as mock_cls:
            mock_cls.return_value = MagicMock()
            provider = ProviderFactory.create(cfg)
        from src.generation.providers.openai import OpenAIProvider
        assert isinstance(provider, OpenAIProvider)

    def test_factory_case_insensitive(self):
        cfg = _cfg(llm_provider="GEMINI")
        with patch("src.generation.providers.gemini.ChatGoogleGenerativeAI") as mock_cls:
            mock_cls.return_value = MagicMock()
            provider = ProviderFactory.create(cfg)
        assert provider is not None


class TestGeminiProvider:
    def _make_provider(self, cfg: AppConfig | None = None):
        from src.generation.providers.gemini import GeminiProvider
        config = cfg or _cfg()
        with patch("src.generation.providers.gemini.ChatGoogleGenerativeAI") as mock_cls:
            mock_model = MagicMock()
            mock_cls.return_value = mock_model
            provider = GeminiProvider(config)
            provider._model = mock_model
        return provider

    def test_generate_returns_string(self):
        provider = self._make_provider()
        provider._model.invoke.return_value = MagicMock(content="Legal answer.")
        result = provider.generate("Test prompt")
        assert result == "Legal answer."

    def test_generate_raises_llm_provider_error_on_failure(self):
        provider = self._make_provider()
        provider._model.invoke.side_effect = RuntimeError("API down")
        with pytest.raises(LLMProviderError, match="Gemini API call failed"):
            provider.generate("Test prompt")

    def test_generate_passes_prompt_to_model(self):
        provider = self._make_provider()
        provider._model.invoke.return_value = MagicMock(content="ok")
        provider.generate("specific prompt text")
        provider._model.invoke.assert_called_once_with("specific prompt text")


class TestOpenAIProvider:
    def _make_provider(self, cfg: AppConfig | None = None):
        from src.generation.providers.openai import OpenAIProvider
        config = cfg or _cfg(llm_provider="openai")
        with patch("src.generation.providers.openai.ChatOpenAI") as mock_cls:
            mock_model = MagicMock()
            mock_cls.return_value = mock_model
            provider = OpenAIProvider(config)
            provider._model = mock_model
        return provider

    def test_generate_returns_string(self):
        provider = self._make_provider()
        provider._model.invoke.return_value = MagicMock(content="OpenAI response.")
        result = provider.generate("Test prompt")
        assert result == "OpenAI response."

    def test_generate_raises_llm_provider_error_on_failure(self):
        provider = self._make_provider()
        provider._model.invoke.side_effect = RuntimeError("Rate limit")
        with pytest.raises(LLMProviderError, match="OpenAI API call failed"):
            provider.generate("Test prompt")


class TestBaseLLMProvider:
    def test_base_is_abstract(self):
        with pytest.raises(TypeError):
            BaseLLMProvider()  # type: ignore

    def test_llm_provider_error_is_runtime_error(self):
        assert issubclass(LLMProviderError, RuntimeError)
