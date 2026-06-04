"""Provider-independent cost tracking for embedding and LLM API calls.

Estimates costs based on token counts returned by provider APIs. Each provider
tracks embedding tokens and LLM tokens (input + output) separately.

Costs are stored in MongoDB alongside operational logs for historical analysis.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional

from src.core.config import AppConfig

logger = logging.getLogger(__name__)

_EMBEDDING_COSTS = {
    "voyage": {"voyage-law-2": 0.12 / 1_000_000},
    "openai": {"text-embedding-3-small": 0.02 / 1_000_000, "text-embedding-3-large": 0.13 / 1_000_000},
    "cohere": {"embed-english-v3.0": 0.10 / 1_000_000},
}

_LLM_COSTS = {
    "openai": {
        "gpt-4o": {"input": 5.00 / 1_000_000, "output": 15.00 / 1_000_000},
        "gpt-4-turbo": {"input": 10.00 / 1_000_000, "output": 30.00 / 1_000_000},
    },
    "anthropic": {
        "claude-3-opus": {"input": 15.00 / 1_000_000, "output": 75.00 / 1_000_000},
        "claude-3-sonnet": {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
        "claude-3-haiku": {"input": 0.25 / 1_000_000, "output": 1.25 / 1_000_000},
    },
    "gemini": {
        "gemini-1.5-flash": {"input": 0.075 / 1_000_000, "output": 0.30 / 1_000_000},
        "gemini-1.5-pro": {"input": 3.50 / 1_000_000, "output": 10.50 / 1_000_000},
    },
}


@dataclass
class EmbeddingCost:
    """Cost breakdown for a single embedding operation."""

    provider: str
    model: str
    token_count: int
    estimated_cost_usd: float


@dataclass
class LLMCost:
    """Cost breakdown for a single LLM generation."""

    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


@dataclass
class CostSummary:
    """Aggregated cost metrics across a session or query."""

    total_embedding_cost_usd: float = 0.0
    total_llm_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    embedding_costs: list = field(default_factory=list)
    llm_costs: list = field(default_factory=list)
    embedding_token_count: int = 0
    llm_input_token_count: int = 0
    llm_output_token_count: int = 0


class CostTracker:
    """Tracks API costs across embedding and LLM calls.

    All recording is gated on configuration flags:
    - ``config.track_embedding_costs``: Enable embedding cost tracking.
    - ``config.track_llm_costs``: Enable LLM cost tracking.
    - ``config.track_total_costs``: Enable aggregated cost reporting.

    Args:
        config: Application configuration.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._embedding_costs: list = []
        self._llm_costs: list = []
        self._summary = CostSummary()

    # ── Embedding costs ──────────────────────────────────────────────────────

    def record_embedding_tokens(
        self,
        provider: str,
        model: str,
        token_count: int,
    ) -> Optional[EmbeddingCost]:
        """Record tokens consumed by an embedding API call.

        Args:
            provider: Embedding provider name (e.g., "voyage", "openai").
            model: Specific model used (e.g., "voyage-law-2").
            token_count: Number of tokens consumed.

        Returns:
            EmbeddingCost record if tracking is enabled; None otherwise.
        """
        if not self._config.track_embedding_costs:
            return None

        cost_usd = self._estimate_embedding_cost(provider, model, token_count)
        record = EmbeddingCost(
            provider=provider,
            model=model,
            token_count=token_count,
            estimated_cost_usd=cost_usd,
        )
        self._embedding_costs.append(record)
        self._summary.total_embedding_cost_usd += cost_usd
        self._summary.embedding_token_count += token_count

        logger.debug(
            "Embedding cost recorded: provider=%s model=%s tokens=%d cost=$%.6f",
            provider,
            model,
            token_count,
            cost_usd,
        )
        return record

    # ── LLM costs ────────────────────────────────────────────────────────────

    def record_llm_tokens(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> Optional[LLMCost]:
        """Record tokens consumed by an LLM generation call.

        Args:
            provider: LLM provider name (e.g., "openai", "anthropic").
            model: Specific model used.
            input_tokens: Number of input (context) tokens.
            output_tokens: Number of output (completion) tokens.

        Returns:
            LLMCost record if tracking is enabled; None otherwise.
        """
        if not self._config.track_llm_costs:
            return None

        cost_usd = self._estimate_llm_cost(provider, model, input_tokens, output_tokens)
        record = LLMCost(
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=cost_usd,
        )
        self._llm_costs.append(record)
        self._summary.total_llm_cost_usd += cost_usd
        self._summary.llm_input_token_count += input_tokens
        self._summary.llm_output_token_count += output_tokens

        logger.debug(
            "LLM cost recorded: provider=%s model=%s input=%d output=%d cost=$%.6f",
            provider,
            model,
            input_tokens,
            output_tokens,
            cost_usd,
        )
        return record

    # ── Summary ──────────────────────────────────────────────────────────────

    def get_summary(self) -> CostSummary:
        """Return the current aggregated cost summary.

        The summary includes per-call details and totals. If
        ``config.track_total_costs`` is False, the summary is empty.
        """
        if not self._config.track_total_costs:
            return CostSummary()

        self._summary.embedding_costs = list(self._embedding_costs)
        self._summary.llm_costs = list(self._llm_costs)
        self._summary.total_cost_usd = (
            self._summary.total_embedding_cost_usd + self._summary.total_llm_cost_usd
        )
        return self._summary

    def reset(self) -> None:
        """Reset all tracking data to zero."""
        self._embedding_costs.clear()
        self._llm_costs.clear()
        self._summary = CostSummary()
        logger.info("Cost tracker reset")

    # ── Cost estimation ──────────────────────────────────────────────────────

    @staticmethod
    def _estimate_embedding_cost(provider: str, model: str, token_count: int) -> float:
        """Estimate the cost of an embedding API call in USD."""
        providers = _EMBEDDING_COSTS.get(provider, {})
        if not providers:
            logger.warning(
                "Unknown embedding provider for cost estimation: %s", provider
            )
            return 0.0

        price_per_token = providers.get(model, 0.0)
        if price_per_token == 0.0:
            logger.warning(
                "Unknown embedding model for cost estimation: provider=%s model=%s",
                provider,
                model,
            )

        return token_count * price_per_token

    @staticmethod
    def _estimate_llm_cost(
        provider: str, model: str, input_tokens: int, output_tokens: int
    ) -> float:
        """Estimate the cost of an LLM generation call in USD."""
        providers = _LLM_COSTS.get(provider, {})
        if not providers:
            logger.warning("Unknown LLM provider for cost estimation: %s", provider)
            return 0.0

        rates = providers.get(model, {})
        if not rates:
            logger.warning(
                "Unknown LLM model for cost estimation: provider=%s model=%s",
                provider,
                model,
            )
            return 0.0

        input_rate = rates.get("input", 0.0)
        output_rate = rates.get("output", 0.0)
        return input_tokens * input_rate + output_tokens * output_rate
