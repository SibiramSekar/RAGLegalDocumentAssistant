"""OpenAI LLM provider implementation.

Wraps the ``langchain_openai`` ChatOpenAI model.  All model parameters
are sourced from ``AppConfig`` — no hardcoded values exist here.

The provider requires ``OPENAI_API_KEY`` to be set in the environment
(loaded via ``AppConfig``).
"""

from __future__ import annotations

import logging

try:
    from langchain_openai import ChatOpenAI
except ImportError as _exc:
    raise ImportError(
        "langchain-openai is required for the OpenAI provider. "
        "Install it with: pip install langchain-openai"
    ) from _exc

from src.core.config import AppConfig
from src.generation.providers.base import BaseLLMProvider, LLMProviderError

logger = logging.getLogger(__name__)


class OpenAIProvider(BaseLLMProvider):
    """Calls the OpenAI Chat Completions API via LangChain.

    Args:
        config: Application configuration supplying model name,
            temperature, max output tokens, and API key.
    """

    def __init__(self, config: AppConfig) -> None:
        self._model = ChatOpenAI(
            model=config.model_name,
            temperature=config.temperature,
            max_tokens=config.max_output_tokens,
            api_key=config.openai_api_key,
        )
        logger.debug(
            "OpenAIProvider initialised: model=%s temperature=%s",
            config.model_name,
            config.temperature,
        )

    def generate(self, prompt: str) -> str:
        """Generate a completion using the OpenAI API.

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
            raise LLMProviderError(f"OpenAI API call failed: {exc}") from exc
