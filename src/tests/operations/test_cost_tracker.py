"""Tests for cost tracking operations."""

from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.operations.cost_tracker import CostTracker


@pytest.fixture
def config_tracking_enabled() -> AppConfig:
    """Config with all cost tracking enabled."""
    cfg = AppConfig()
    cfg.track_embedding_costs = True
    cfg.track_llm_costs = True
    cfg.track_total_costs = True
    cfg.embedding_provider = "voyage"
    cfg.embedding_model = "voyage-law-2"
    cfg.llm_provider = "openai"
    cfg.model_name = "gpt-4o"
    return cfg


@pytest.fixture
def config_tracking_disabled() -> AppConfig:
    """Config with all cost tracking disabled."""
    cfg = AppConfig()
    cfg.track_embedding_costs = False
    cfg.track_llm_costs = False
    cfg.track_total_costs = False
    return cfg


class TestCostTracker:
    """Test suite for CostTracker."""

    def test_initialization(self, config_tracking_enabled: AppConfig) -> None:
        """Test CostTracker initialization."""
        tracker = CostTracker(config_tracking_enabled)
        assert tracker is not None

    def test_embedding_cost_recording_enabled(
        self, config_tracking_enabled: AppConfig
    ) -> None:
        """Test recording embedding costs when enabled."""
        tracker = CostTracker(config_tracking_enabled)
        cost = tracker.record_embedding_tokens("voyage", "voyage-law-2", 1000)

        assert cost is not None
        assert cost.provider == "voyage"
        assert cost.model == "voyage-law-2"
        assert cost.token_count == 1000
        assert cost.estimated_cost_usd > 0

    def test_embedding_cost_recording_disabled(
        self, config_tracking_disabled: AppConfig
    ) -> None:
        """Test recording embedding costs when disabled returns None."""
        tracker = CostTracker(config_tracking_disabled)
        cost = tracker.record_embedding_tokens("voyage", "voyage-law-2", 1000)

        assert cost is None

    def test_llm_cost_recording_enabled(self, config_tracking_enabled: AppConfig) -> None:
        """Test recording LLM costs when enabled."""
        tracker = CostTracker(config_tracking_enabled)
        cost = tracker.record_llm_tokens("openai", "gpt-4o", 1000, 500)

        assert cost is not None
        assert cost.provider == "openai"
        assert cost.model == "gpt-4o"
        assert cost.input_tokens == 1000
        assert cost.output_tokens == 500
        assert cost.estimated_cost_usd > 0

    def test_llm_cost_recording_disabled(
        self, config_tracking_disabled: AppConfig
    ) -> None:
        """Test recording LLM costs when disabled returns None."""
        tracker = CostTracker(config_tracking_disabled)
        cost = tracker.record_llm_tokens("openai", "gpt-4o", 1000, 500)

        assert cost is None

    def test_cost_summary_enabled(self, config_tracking_enabled: AppConfig) -> None:
        """Test cost summary when tracking is enabled."""
        tracker = CostTracker(config_tracking_enabled)
        tracker.record_embedding_tokens("voyage", "voyage-law-2", 1000)
        tracker.record_llm_tokens("openai", "gpt-4o", 1000, 500)

        summary = tracker.get_summary()
        assert summary.total_embedding_cost_usd > 0
        assert summary.total_llm_cost_usd > 0
        assert summary.total_cost_usd > 0
        assert len(summary.embedding_costs) == 1
        assert len(summary.llm_costs) == 1

    def test_cost_summary_disabled(self, config_tracking_disabled: AppConfig) -> None:
        """Test cost summary when tracking is disabled."""
        tracker = CostTracker(config_tracking_disabled)
        summary = tracker.get_summary()

        assert summary.total_embedding_cost_usd == 0.0
        assert summary.total_llm_cost_usd == 0.0
        assert summary.total_cost_usd == 0.0

    def test_cost_reset(self, config_tracking_enabled: AppConfig) -> None:
        """Test resetting cost tracker."""
        tracker = CostTracker(config_tracking_enabled)
        tracker.record_embedding_tokens("voyage", "voyage-law-2", 1000)
        tracker.record_llm_tokens("openai", "gpt-4o", 1000, 500)

        summary = tracker.get_summary()
        assert summary.total_cost_usd > 0

        tracker.reset()
        summary = tracker.get_summary()
        assert summary.total_cost_usd == 0.0

    def test_unknown_embedding_provider(self, config_tracking_enabled: AppConfig) -> None:
        """Test handling of unknown embedding provider."""
        tracker = CostTracker(config_tracking_enabled)
        cost = tracker.record_embedding_tokens("unknown_provider", "unknown-model", 1000)

        # Should still record but with zero cost
        assert cost is not None
        assert cost.estimated_cost_usd == 0.0

    def test_unknown_llm_provider(self, config_tracking_enabled: AppConfig) -> None:
        """Test handling of unknown LLM provider."""
        tracker = CostTracker(config_tracking_enabled)
        cost = tracker.record_llm_tokens("unknown_provider", "unknown-model", 1000, 500)

        # Should still record but with zero cost
        assert cost is not None
        assert cost.estimated_cost_usd == 0.0
