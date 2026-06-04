"""EvaluationService — single public entry point for the evaluation subsystem.

Callers instantiate ``EvaluationService`` with an ``AppConfig``,
``RetrievalService``, and ``GenerationService``, then call ``run()``.
The service coordinates:

    1. ``DatasetValidator`` — validates configuration bounds.
    2. ``DatasetLoader``    — loads the evaluation dataset from disk.
    3. ``EvaluationFramework`` — executes the dataset against the pipeline.
    4. ``ReportGenerator`` — assembles the structured report.
    5. ``EvaluationRepository`` — persists the result and loads prior runs.

All collaborators can be injected for testing.  The service does not
contain any evaluation logic itself — it only coordinates collaborators.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from src.core.config import AppConfig
from src.evaluation.benchmark import BenchmarkResult, BenchmarkRunner
from src.evaluation.datasets import DatasetLoader, DatasetValidator, EvaluationDataset
from src.evaluation.framework import EvaluationFramework
from src.evaluation.reports import EvaluationReport, ReportGenerator
from src.evaluation.repository import EvaluationRepository
from src.generation.service import GenerationService
from src.retrieval.service import RetrievalService

logger = logging.getLogger(__name__)


@dataclass
class EvaluationRunSummary:
    """Return value of ``EvaluationService.run()``.

    Attributes:
        report: The fully assembled evaluation report.
        report_text: Human-readable text summary.
        result_path: Filesystem path of the persisted result file.
    """

    report: EvaluationReport
    report_text: str
    result_path: str


class EvaluationService:
    """Facade for the evaluation subsystem.

    Args:
        config: Application configuration.
        retrieval_service: Production retrieval layer entry point.
        generation_service: Production generation layer entry point.
        dataset_loader: Override for testing.
        dataset_validator: Override for testing.
        framework: Override for testing.
        report_generator: Override for testing.
        repository: Override for testing.
    """

    def __init__(
        self,
        config: AppConfig,
        retrieval_service: RetrievalService,
        generation_service: GenerationService,
        dataset_loader: Optional[DatasetLoader] = None,
        dataset_validator: Optional[DatasetValidator] = None,
        framework: Optional[EvaluationFramework] = None,
        report_generator: Optional[ReportGenerator] = None,
        repository: Optional[EvaluationRepository] = None,
    ) -> None:
        self._config = config
        self._loader = dataset_loader or DatasetLoader(config)
        self._validator = dataset_validator or DatasetValidator()
        self._framework = framework or EvaluationFramework(
            config=config,
            retrieval_service=retrieval_service,
            generation_service=generation_service,
        )
        self._report_gen = report_generator or ReportGenerator()
        self._repo = repository or EvaluationRepository(config)

    def run(self, dataset_path_override: Optional[str] = None) -> EvaluationRunSummary:
        """Execute a complete evaluation run.

        Args:
            dataset_path_override: Optional path to a dataset file.  When
                omitted, ``config.evaluation_dataset_path`` is used.

        Returns:
            An ``EvaluationRunSummary`` with the report and persistence path.

        Raises:
            ConfigValidationError: If the configuration fails bounds checks.
            DatasetLoadError: If the dataset file is missing or invalid.
        """
        self._validator.validate(self._config)

        dataset: EvaluationDataset = self._loader.load(dataset_path_override)

        retrieval_metrics, generation_metrics, benchmark_result = self._framework.run(dataset)

        prior_data = self._repo.load_latest()
        prior_benchmark: Optional[BenchmarkResult] = None
        if prior_data is not None:
            prior_benchmark = self._deserialise_benchmark(prior_data)

        report = self._report_gen.generate(
            run_id=benchmark_result.run_id,
            retrieval_metrics=retrieval_metrics,
            generation_metrics=generation_metrics,
            benchmark_result=benchmark_result,
            prior_benchmark=prior_benchmark,
        )

        report_dict = self._report_gen.to_dict(report)
        saved_path = self._repo.save(benchmark_result.run_id, report_dict)

        report_text = self._report_gen.to_text(report)
        logger.info("Evaluation run complete: %s", benchmark_result.run_id)

        return EvaluationRunSummary(
            report=report,
            report_text=report_text,
            result_path=str(saved_path),
        )

    @staticmethod
    def _deserialise_benchmark(data: dict) -> Optional[BenchmarkResult]:
        """Reconstruct a minimal ``BenchmarkResult`` from a persisted dict.

        Only the fields required for ``BenchmarkComparator.compare`` are
        populated; the rest default to empty.
        """
        try:
            bench = data.get("benchmark", {})
            return BenchmarkResult(
                run_id=bench.get("run_id", ""),
                config_snapshot=bench.get("config_snapshot", {}),
                query_count=bench.get("query_count", 0),
                embedding_latency=[bench.get("avg_embedding_latency_ms", 0.0)],
                vector_latency=[bench.get("avg_vector_latency_ms", 0.0)],
                llm_latency=[bench.get("avg_llm_latency_ms", 0.0)],
                grounded_count=bench.get("grounded_count", 0),
                fallback_count=bench.get("fallback_count", 0),
                guardrail_count=bench.get("guardrail_count", 0),
                grounding_accuracy=bench.get("grounding_accuracy", 0.0),
                grounding_passed=bench.get("grounding_passed", False),
            )
        except Exception as exc:
            logger.warning("Could not deserialise prior benchmark: %s", exc)
            return None
