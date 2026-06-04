"""Gemini LLM provider implementation.

Wraps the ``langchain_google_genai`` ChatGoogleGenerativeAI model.
All model parameters are sourced from ``AppConfig`` — no hardcoded
values exist in this module.

The provider requires ``GEMINI_API_KEY`` to be set in the environment
(loaded via ``AppConfig``).
"""

from __future__ import annotations

import logging

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError as _exc:
    raise ImportError(
        "langchain-google-genai is required for the Gemini provider. "
        "Install it with: pip install langchain-google-genai"
    ) from _exc

from src.core.config import AppConfig
from src.generation.providers.base import BaseLLMProvider, LLMProviderError

logger = logging.getLogger(__name__)


class GeminiProvider(BaseLLMProvider):
    """Calls the Google Gemini API via LangChain.

    Args:
        config: Application configuration supplying model name,
            temperature, max output tokens, and API key.
    """

    def __init__(self, config: AppConfig) -> None:
        self._model = ChatGoogleGenerativeAI(
            model=config.model_name,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
            google_api_key=config.gemini_api_key,
        )
        logger.debug(
            "GeminiProvider initialised: model=%s temperature=%s",
            config.model_name,
            config.temperature,
        )

    def generate(self, prompt: str) -> str:
        """Generate a completion using the Gemini API.

        Args:
            prompt: Fully assembled prompt string.

        Returns:
            Model response text.

        Raises:
            LLMProviderError: On API failure.
        """
        try:
            response = self._model.invoke(prompt)
            return response.content
        except Exception as exc:
            raise LLMProviderError(f"Gemini API call failed: {exc}") from exc
