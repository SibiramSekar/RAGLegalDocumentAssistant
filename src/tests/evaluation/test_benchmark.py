"""Tests for src/evaluation/benchmark.py."""

from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.evaluation.benchmark import (
    BenchmarkComparator,
    BenchmarkDelta,
    BenchmarkResult,
    BenchmarkRunner,
    LatencyMeasurement,
)


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "benchmark_latency_embedding_ms": 300,
        "benchmark_latency_vector_ms": 150,
        "benchmark_latency_llm_ms": 2500,
        "benchmark_grounding_accuracy": 1.0,
        "benchmark_cost_query_batch_size": 100,
        "test_sample_size": 100,
        "embedding_provider": "voyage",
        "embedding_model": "voyage-law-2",
        "llm_provider": "gemini",
        "model_name": "gemini-1.5-flash",
        "top_k": 10,
        "similarity_threshold": 0.5,
        "chunk_size": 1000,
        "chunk_overlap": 200,
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


def _build_result(runner: BenchmarkRunner, **kwargs) -> BenchmarkResult:
    defaults = {
        "run_id": "2024-01-01T00:00:00+00:00",
        "query_count": 10,
        "embedding_latencies": [100.0] * 10,
        "vector_latencies": [80.0] * 10,
        "llm_latencies": [500.0] * 10,
        "grounded_count": 10,
        "fallback_count": 0,
        "guardrail_count": 0,
    }
    defaults.update(kwargs)
    return runner.build_result(**defaults)


class TestBenchmarkRunner:
    def test_time_call_returns_result_and_elapsed(self):
        result, ms = BenchmarkRunner.time_call(lambda: 42)
        assert result == 42
        assert isinstance(ms, float)
        assert ms >= 0.0

    def test_build_result_returns_benchmark_result(self):
        runner = BenchmarkRunner(_cfg())
        result = _build_result(runner)
        assert isinstance(result, BenchmarkResult)

    def test_grounding_accuracy_computed_correctly(self):
        runner = BenchmarkRunner(_cfg())
        result = _build_result(runner, query_count=10, grounded_count=8)
        assert result.grounding_accuracy == pytest.approx(0.8)

    def test_grounding_passed_when_all_grounded(self):
        runner = BenchmarkRunner(_cfg())
        result = _build_result(runner, query_count=10, grounded_count=10)
        assert result.grounding_passed is True

    def test_grounding_failed_when_partial(self):
        runner = BenchmarkRunner(_cfg())
        result = _build_result(runner, query_count=10, grounded_count=8)
        assert result.grounding_passed is False

    def test_latency_measurements_created(self):
        runner = BenchmarkRunner(_cfg())
        result = _build_result(runner)
        assert len(result.latency_measurements) == 3

    def test_embedding_latency_pass_within_target(self):
        runner = BenchmarkRunner(_cfg(benchmark_latency_embedding_ms=300))
        result = _build_result(runner, embedding_latencies=[100.0] * 5)
        emb_measurement = next(m for m in result.latency_measurements if m.stage == "embedding_api")
        assert emb_measurement.passed is True

    def test_embedding_latency_fail_above_target(self):
        runner = BenchmarkRunner(_cfg(benchmark_latency_embedding_ms=50))
        result = _build_result(runner, embedding_latencies=[200.0] * 5)
        emb_measurement = next(m for m in result.latency_measurements if m.stage == "embedding_api")
        assert emb_measurement.passed is False

    def test_vector_latency_pass_within_target(self):
        runner = BenchmarkRunner(_cfg(benchmark_latency_vector_ms=150))
        result = _build_result(runner, vector_latencies=[100.0] * 5)
        vec_measurement = next(m for m in result.latency_measurements if m.stage == "vector_query")
        assert vec_measurement.passed is True

    def test_llm_latency_pass_within_target(self):
        runner = BenchmarkRunner(_cfg(benchmark_latency_llm_ms=2500))
        result = _build_result(runner, llm_latencies=[1000.0] * 5)
        llm_measurement = next(m for m in result.latency_measurements if m.stage == "llm_generation")
        assert llm_measurement.passed is True

    def test_config_snapshot_captured(self):
        runner = BenchmarkRunner(_cfg())
        result = _build_result(runner)
        assert "embedding_provider" in result.config_snapshot
        assert "llm_provider" in result.config_snapshot
        assert "top_k" in result.config_snapshot

    def test_zero_query_count_grounding_accuracy_zero(self):
        runner = BenchmarkRunner(_cfg())
        result = _build_result(runner, query_count=0, grounded_count=0,
                               embedding_latencies=[], vector_latencies=[], llm_latencies=[])
        assert result.grounding_accuracy == pytest.approx(0.0)

    def test_empty_latency_lists_handled(self):
        runner = BenchmarkRunner(_cfg())
        result = _build_result(runner, query_count=0,
                               embedding_latencies=[], vector_latencies=[], llm_latencies=[])
        emb = next(m for m in result.latency_measurements if m.stage == "embedding_api")
        assert emb.elapsed_ms == pytest.approx(0.0)


class TestBenchmarkComparator:
    def _make_result(self, grounding: float, emb: float, vec: float, llm: float) -> BenchmarkResult:
        runner = BenchmarkRunner(_cfg())
        return _build_result(
            runner,
            query_count=10,
            grounded_count=int(grounding * 10),
            embedding_latencies=[emb] * 10,
            vector_latencies=[vec] * 10,
            llm_latencies=[llm] * 10,
        )

    def test_compare_returns_deltas(self):
        baseline = self._make_result(1.0, 100.0, 80.0, 500.0)
        current = self._make_result(0.9, 120.0, 90.0, 600.0)
        deltas = BenchmarkComparator().compare(baseline, current)
        assert len(deltas) == 4

    def test_grounding_improved_when_higher(self):
        baseline = self._make_result(0.8, 100.0, 80.0, 500.0)
        current = self._make_result(1.0, 100.0, 80.0, 500.0)
        deltas = BenchmarkComparator().compare(baseline, current)
        grounding_delta = next(d for d in deltas if d.metric == "grounding_accuracy")
        assert grounding_delta.improved is True
        assert grounding_delta.delta > 0

    def test_latency_improved_when_lower(self):
        baseline = self._make_result(1.0, 200.0, 80.0, 500.0)
        current = self._make_result(1.0, 100.0, 80.0, 500.0)
        deltas = BenchmarkComparator().compare(baseline, current)
        emb_delta = next(d for d in deltas if d.metric == "avg_embedding_latency_ms")
        assert emb_delta.improved is True
        assert emb_delta.delta < 0

    def test_delta_values_computed_correctly(self):
        baseline = self._make_result(0.9, 100.0, 80.0, 500.0)
        current = self._make_result(0.9, 150.0, 80.0, 500.0)
        deltas = BenchmarkComparator().compare(baseline, current)
        emb_delta = next(d for d in deltas if d.metric == "avg_embedding_latency_ms")
        assert emb_delta.delta == pytest.approx(50.0)
        assert emb_delta.baseline_value == pytest.approx(100.0)
        assert emb_delta.current_value == pytest.approx(150.0)

    def test_delta_is_benchmark_delta_type(self):
        baseline = self._make_result(1.0, 100.0, 80.0, 500.0)
        current = self._make_result(1.0, 100.0, 80.0, 500.0)
        deltas = BenchmarkComparator().compare(baseline, current)
        for d in deltas:
            assert isinstance(d, BenchmarkDelta)
