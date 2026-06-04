"""Abstract base class for all LLM provider implementations.

A provider wraps a specific LLM vendor API and exposes a single
``generate`` method.  The generation orchestrator depends only on this
interface, so swapping providers requires only changing the factory
configuration — no changes to orchestration logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseLLMProvider(ABC):
    """Vendor-agnostic interface for text generation.

    All concrete providers must implement ``generate``.  Constructor
    arguments are provider-specific; the factory is responsible for
    instantiation.
    """

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate a completion for *prompt*.

        Args:
            prompt: The fully assembled prompt string (system + context + query).

        Returns:
            The model's text response.

        Raises:
            LLMProviderError: If the underlying API call fails.
        """


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider call fails unrecoverably."""
