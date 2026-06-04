"""Provider factory — maps config strings to concrete LLM provider classes.

Adding a new provider requires only:
  1. Implementing ``BaseLLMProvider`` in a new module.
  2. Registering it in ``PROVIDER_REGISTRY`` below.

No changes to the orchestrator or service are needed.
"""

from __future__ import annotations

import logging
from typing import Dict, Type

from src.core.config import AppConfig
from src.generation.providers.base import BaseLLMProvider

logger = logging.getLogger(__name__)

# Registry maps provider name (as written in config.json) to its class.
# Import lazily inside the class to avoid hard SDK dependencies at import time.
_PROVIDER_REGISTRY: Dict[str, str] = {
    "gemini": "src.generation.providers.gemini.GeminiProvider",
    "openai": "src.generation.providers.openai.OpenAIProvider",
}


def _import_class(dotted_path: str) -> Type[BaseLLMProvider]:
    """Import and return a class given its fully qualified dotted path."""
    module_path, class_name = dotted_path.rsplit(".", 1)
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


class ProviderFactory:
    """Creates ``BaseLLMProvider`` instances from configuration.

    Usage::

        provider = ProviderFactory.create(config)
        response = provider.generate(prompt)
    """

    @staticmethod
    def create(config: AppConfig) -> BaseLLMProvider:
        """Instantiate the provider specified by ``config.llm_provider``.

        Args:
            config: Application configuration.

        Returns:
            A ready-to-use ``BaseLLMProvider`` instance.

        Raises:
            ValueError: If ``config.llm_provider`` is not in the registry.
        """
        provider_key = config.llm_provider.lower()
        if provider_key not in _PROVIDER_REGISTRY:
            raise ValueError(
                f"Unknown LLM provider '{config.llm_provider}'. "
                f"Supported providers: {sorted(_PROVIDER_REGISTRY.keys())}."
            )

        cls = _import_class(_PROVIDER_REGISTRY[provider_key])
        logger.info("Creating LLM provider: %s", config.llm_provider)
        return cls(config)

    @staticmethod
    def supported_providers() -> list[str]:
        """Return the list of registered provider names."""
        return sorted(_PROVIDER_REGISTRY.keys())
