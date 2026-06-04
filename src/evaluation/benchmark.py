"""Benchmarking layer for the Legal RAG evaluation subsystem.

Implements the latency and grounding baselines defined in
docs/evaluation/51_Benchmarking.md:

* Embedding API response < ``config.benchmark_latency_embedding_ms`` ms
* MongoDB vector query < ``config.benchmark_latency_vector_ms`` ms
* LLM generation < ``config.benchmark_latency_llm_ms`` ms
* Grounding accuracy == ``config.benchmark_grounding_accuracy``
* Cost tracking per ``config.benchmark_cost_query_batch_size`` queries

``BenchmarkResult``
    Captures all timing and quality measurements from a single benchmark run.

``BenchmarkRunner``
    Instruments a generation pipeline call and captures timing for each
    pipeline stage.  All baseline values come from config — nothing is
    hardcoded.

``BenchmarkComparator``
    Compares two ``BenchmarkResult`` objects and reports deltas.  Used by
    the reporting layer for historical comparisons and regression detection.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, TypeVar

from src.core.config import AppConfig

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class LatencyMeasurement:
    """Elapsed time (in milliseconds) for a single pipeline stage.

    Attributes:
        stage: Human-readable stage name.
        elapsed_ms: Measured duration in milliseconds.
        target_ms: Configured baseline target.
        passed: ``True`` when ``elapsed_ms`` is within the target.
    """

    stage: str
    elapsed_ms: float
    target_ms: int
    passed: bool


@dataclass
class BenchmarkResult:
    """Complete measurements from a single benchmark run.

    Attributes:
        run_id: Unique identifier for this benchmark run (ISO timestamp).
        config_snapshot: Key config parameters for reproducibility.
        query_count: Number of queries executed in this run.
        embedding_latency: Embedding stage timing per query (ms).
        vector_latency: Vector search stage timing per query (ms).
        llm_latency: LLM generation stage timing per query (ms).
        grounded_count: Queries answered without hallucination.
        fallback_count: Queries that triggered raw-chunk fallback.
        guardrail_count: Queries blocked by guardrails.
        grounding_accuracy: ``grounded_count / query_count``.
        grounding_passed: Whether grounding accuracy met the target.
        total_tokens: Approximate token usage across all queries.
        cost_per_batch: Estimated cost for every N queries (placeholder; 0.0
            until a cost model is integrated).
        latency_measurements: Per-stage latency details.
    """

    run_id: str
    config_snapshot: dict
    query_count: int
    embedding_latency: List[float] = field(default_factory=list)
    vector_latency: List[float] = field(default_factory=list)
    llm_latency: List[float] = field(default_factory=list)
    grounded_count: int = 0
    fallback_count: int = 0
    guardrail_count: int = 0
    grounding_accuracy: float = 0.0
    grounding_passed: bool = False
    total_tokens: int = 0
    cost_per_batch: float = 0.0
    latency_measurements: List[LatencyMeasurement] = field(default_factory=list)


@dataclass(frozen=True)
class BenchmarkDelta:
    """Difference between two benchmark runs for a single numeric metric.

    Attributes:
        metric: Name of the metric being compared.
        baseline_value: Value from the earlier (reference) run.
        current_value: Value from the later (current) run.
        delta: ``current_value - baseline_value``.
        improved: ``True`` when the change is in the desired direction.
    """

    metric: str
    baseline_value: float
    current_value: float
    delta: float
    improved: bool


class BenchmarkRunner:
    """Instruments pipeline stage timings and measures grounding accuracy.

    All baseline thresholds come from ``config`` — nothing is hardcoded.
    ``BenchmarkRunner`` does not execute the pipeline itself; the caller
    provides timing values measured externally (from ``EvaluationFramework``),
    so retrieval and generation logic is not duplicated here.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    @staticmethod
    def time_call(fn: Callable[[], T]) -> tuple[T, float]:
        """Execute *fn* and return ``(result, elapsed_ms)``.

        Args:
            fn: A zero-argument callable wrapping a single pipeline stage.

        Returns:
            A tuple of the callable's return value and elapsed milliseconds.
        """
        start = time.perf_counter()
        result = fn()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return result, elapsed_ms

    def build_result(
        self,
        run_id: str,
        query_count: int,
        embedding_latencies: List[float],
        vector_latencies: List[float],
        llm_latencies: List[float],
        grounded_count: int,
        fallback_count: int,
        guardrail_count: int,
    ) -> BenchmarkResult:
        """Assemble a ``BenchmarkResult`` from collected timing data.

        Args:
            run_id: Unique identifier for this run (typically an ISO timestamp).
            query_count: Total queries executed.
            embedding_latencies: Per-query embedding stage elapsed times (ms).
            vector_latencies: Per-query vector search elapsed times (ms).
            llm_latencies: Per-query LLM generation elapsed times (ms).
            grounded_count: Number of grounded (non-fallback) responses.
            fallback_count: Number of raw-chunk fallback responses.
            guardrail_count: Number of guardrail-blocked responses.

        Returns:
            A complete ``BenchmarkResult``.
        """
        grounding_accuracy = grounded_count / query_count if query_count > 0 else 0.0
        grounding_passed = grounding_accuracy >= self._config.benchmark_grounding_accuracy

        measurements = self._build_latency_measurements(
            embedding_latencies, vector_latencies, llm_latencies
        )

        config_snapshot = {
            "embedding_provider": self._config.embedding_provider,
            "embedding_model": self._config.embedding_model,
            "llm_provider": self._config.llm_provider,
            "model_name": self._config.model_name,
            "top_k": self._config.top_k,
            "similarity_threshold": self._config.similarity_threshold,
            "chunk_size": self._config.chunk_size,
            "chunk_overlap": self._config.chunk_overlap,
        }

        result = BenchmarkResult(
            run_id=run_id,
            config_snapshot=config_snapshot,
            query_count=query_count,
            embedding_latency=embedding_latencies,
            vector_latency=vector_latencies,
            llm_latency=llm_latencies,
            grounded_count=grounded_count,
            fallback_count=fallback_count,
            guardrail_count=guardrail_count,
            grounding_accuracy=grounding_accuracy,
            grounding_passed=grounding_passed,
            latency_measurements=measurements,
        )
        logger.info(
            "Benchmark result built: queries=%d grounding=%.2f%% grounding_passed=%s",
            query_count,
            grounding_accuracy * 100,
            grounding_passed,
        )
        return result

    def _build_latency_measurements(
        self,
        embedding_latencies: List[float],
        vector_latencies: List[float],
        llm_latencies: List[float],
    ) -> List[LatencyMeasurement]:
        measurements: List[LatencyMeasurement] = []

        def _avg(values: List[float]) -> float:
            return sum(values) / len(values) if values else 0.0

        avg_emb = _avg(embedding_latencies)
        avg_vec = _avg(vector_latencies)
        avg_llm = _avg(llm_latencies)

        measurements.append(LatencyMeasurement(
            stage="embedding_api",
            elapsed_ms=avg_emb,
            target_ms=self._config.benchmark_latency_embedding_ms,
            passed=avg_emb <= self._config.benchmark_latency_embedding_ms,
        ))
        measurements.append(LatencyMeasurement(
            stage="vector_query",
            elapsed_ms=avg_vec,
            target_ms=self._config.benchmark_latency_vector_ms,
            passed=avg_vec <= self._config.benchmark_latency_vector_ms,
        ))
        measurements.append(LatencyMeasurement(
            stage="llm_generation",
            elapsed_ms=avg_llm,
            target_ms=self._config.benchmark_latency_llm_ms,
            passed=avg_llm <= self._config.benchmark_latency_llm_ms,
        ))
        return measurements


class BenchmarkComparator:
    """Compares two ``BenchmarkResult`` objects and produces ``BenchmarkDelta`` values.

    Decoupled from metric generation — operates only on already-computed
    ``BenchmarkResult`` objects.  The comparison logic does not depend on
    config so comparisons can be performed offline.
    """

    def compare(
        self,
        baseline: BenchmarkResult,
        current: BenchmarkResult,
    ) -> List[BenchmarkDelta]:
        """Compare *current* against *baseline* and return per-metric deltas.

        Args:
            baseline: The earlier (reference) benchmark run.
            current: The later (current) benchmark run to evaluate.

        Returns:
            List of ``BenchmarkDelta`` objects, one per compared metric.
        """
        deltas: List[BenchmarkDelta] = []

        deltas.append(self._delta(
            "grounding_accuracy",
            baseline.grounding_accuracy,
            current.grounding_accuracy,
            higher_is_better=True,
        ))

        def _avg(values: List[float]) -> float:
            return sum(values) / len(values) if values else 0.0

        deltas.append(self._delta(
            "avg_embedding_latency_ms",
            _avg(baseline.embedding_latency),
            _avg(current.embedding_latency),
            higher_is_better=False,
        ))
        deltas.append(self._delta(
            "avg_vector_latency_ms",
            _avg(baseline.vector_latency),
            _avg(current.vector_latency),
            higher_is_better=False,
        ))
        deltas.append(self._delta(
            "avg_llm_latency_ms",
            _avg(baseline.llm_latency),
            _avg(current.llm_latency),
            higher_is_better=False,
        ))
        return deltas

    @staticmethod
    def _delta(
        metric: str,
        baseline_value: float,
        current_value: float,
        higher_is_better: bool,
    ) -> BenchmarkDelta:
        delta = current_value - baseline_value
        improved = delta > 0 if higher_is_better else delta < 0
        return BenchmarkDelta(
            metric=metric,
            baseline_value=baseline_value,
            current_value=current_value,
            delta=delta,
            improved=improved,
        )
