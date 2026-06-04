"""Evaluation framework — orchestrates dataset execution and metric collection.

``EvaluationFramework`` coordinates the full evaluation pipeline:

    EvaluationDataset
      → per-query retrieval via injected ``RetrievalService``
      → per-query generation via injected ``GenerationService``
      → ``RetrievalMetricsCalculator``
      → ``GenerationMetricsCalculator``
      → ``BenchmarkRunner.build_result``

It does **not** duplicate retrieval or generation logic — it consumes the
output of the production services directly.

The framework also measures latency for each pipeline stage using
``BenchmarkRunner.time_call`` so that benchmark timings are captured
automatically during the evaluation run.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import List, Optional

from src.core.config import AppConfig
from src.evaluation.benchmark import BenchmarkResult, BenchmarkRunner
from src.evaluation.datasets import EvaluationDataset
from src.evaluation.generation_metrics import GenerationMetrics, GenerationMetricsCalculator
from src.evaluation.retrieval_metrics import RetrievalMetrics, RetrievalMetricsCalculator
from src.generation.service import GenerationService
from src.retrieval.service import RetrievalService

logger = logging.getLogger(__name__)


class EvaluationFramework:
    """Orchestrates per-query evaluation over a dataset.

    Args:
        config: Application configuration.
        retrieval_service: The production retrieval entry point.
        generation_service: The production generation entry point.
        retrieval_calculator: Override for testing.
        generation_calculator: Override for testing.
        benchmark_runner: Override for testing.
    """

    def __init__(
        self,
        config: AppConfig,
        retrieval_service: RetrievalService,
        generation_service: GenerationService,
        retrieval_calculator: Optional[RetrievalMetricsCalculator] = None,
        generation_calculator: Optional[GenerationMetricsCalculator] = None,
        benchmark_runner: Optional[BenchmarkRunner] = None,
    ) -> None:
        self._config = config
        self._retrieval_service = retrieval_service
        self._generation_service = generation_service
        self._retrieval_calc = retrieval_calculator or RetrievalMetricsCalculator()
        self._generation_calc = generation_calculator or GenerationMetricsCalculator()
        self._benchmark_runner = benchmark_runner or BenchmarkRunner(config)

    def run(self, dataset: EvaluationDataset) -> tuple[
        List[RetrievalMetrics], List[GenerationMetrics], BenchmarkResult
    ]:
        """Execute the full evaluation over *dataset*.

        Args:
            dataset: The loaded evaluation dataset.

        Returns:
            A tuple of (retrieval_metrics, generation_metrics, benchmark_result).
        """
        retrieval_metrics: List[RetrievalMetrics] = []
        generation_metrics: List[GenerationMetrics] = []

        embedding_latencies: List[float] = []
        vector_latencies: List[float] = []
        llm_latencies: List[float] = []

        grounded_count = 0
        fallback_count = 0
        guardrail_count = 0

        sample = dataset.entries[: self._config.test_sample_size]
        logger.info(
            "Evaluation started: %d entries (sample_size=%d)",
            len(sample),
            self._config.test_sample_size,
        )

        for entry in sample:
            try:
                ret_metrics, emb_ms, vec_ms = self._evaluate_retrieval(entry.query, entry.expected_chunk_ids)
                gen_result, gen_metrics, llm_ms = self._evaluate_generation(entry.query, entry.expected_answer_keywords)

                retrieval_metrics.append(ret_metrics)
                generation_metrics.append(gen_metrics)

                embedding_latencies.append(emb_ms)
                vector_latencies.append(vec_ms)
                llm_latencies.append(llm_ms)

                if gen_metrics.fallback_used:
                    fallback_count += 1
                elif gen_metrics.guardrail_triggered:
                    guardrail_count += 1
                else:
                    grounded_count += 1

            except Exception as exc:
                logger.error("Evaluation failed for query %r: %s", entry.query, exc)

        run_id = datetime.now(tz=timezone.utc).isoformat()
        benchmark_result = self._benchmark_runner.build_result(
            run_id=run_id,
            query_count=len(retrieval_metrics),
            embedding_latencies=embedding_latencies,
            vector_latencies=vector_latencies,
            llm_latencies=llm_latencies,
            grounded_count=grounded_count,
            fallback_count=fallback_count,
            guardrail_count=guardrail_count,
        )
        logger.info("Evaluation complete: %d queries processed.", len(retrieval_metrics))
        return retrieval_metrics, generation_metrics, benchmark_result

    def _evaluate_retrieval(
        self,
        query: str,
        expected_chunk_ids: List[str],
    ) -> tuple[RetrievalMetrics, float, float]:
        """Run retrieval for one query and measure embedding + vector latencies.

        Returns:
            (RetrievalMetrics, embedding_ms, vector_ms)
        """
        context, total_ms = self._benchmark_runner.time_call(
            lambda: self._retrieval_service.retrieve(query)
        )
        embedding_ms = context.metadata.get("embedding_ms", 0.0)
        vector_ms = total_ms - embedding_ms

        metrics = self._retrieval_calc.calculate(context, expected_chunk_ids)
        return metrics, embedding_ms, vector_ms

    def _evaluate_generation(
        self,
        query: str,
        expected_keywords: List[str],
    ) -> tuple[object, GenerationMetrics, float]:
        """Run generation for one query and measure LLM latency.

        Returns:
            (GenerationResult, GenerationMetrics, llm_ms)
        """
        result, llm_ms = self._benchmark_runner.time_call(
            lambda: self._generation_service.generate(query)
        )
        metrics = self._generation_calc.calculate(result, expected_keywords)
        return result, metrics, llm_ms
