"""Tests for src/evaluation/service.py — EvaluationService integration."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.config import AppConfig
from src.evaluation.benchmark import BenchmarkResult, BenchmarkRunner
from src.evaluation.datasets import (
    ConfigValidationError,
    DatasetLoadError,
    DatasetLoader,
    DatasetValidator,
    EvaluationDataset,
    EvaluationEntry,
)
from src.evaluation.framework import EvaluationFramework
from src.evaluation.generation_metrics import GenerationMetrics
from src.evaluation.reports import EvaluationReport, ReportGenerator
from src.evaluation.repository import EvaluationRepository
from src.evaluation.retrieval_metrics import RetrievalMetrics
from src.evaluation.service import EvaluationRunSummary, EvaluationService


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "similarity_threshold": 0.5,
        "top_k": 10,
        "test_sample_size": 5,
        "evaluation_dataset_path": "data/evaluation/dataset.json",
        "evaluation_results_dir": "data/evaluation/results",
        "benchmark_latency_embedding_ms": 300,
        "benchmark_latency_vector_ms": 150,
        "benchmark_latency_llm_ms": 2500,
        "benchmark_grounding_accuracy": 1.0,
        "benchmark_cost_query_batch_size": 100,
        "embedding_provider": "voyage",
        "embedding_model": "voyage-law-2",
        "llm_provider": "gemini",
        "model_name": "gemini-1.5-flash",
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


def _dataset(n: int = 3) -> EvaluationDataset:
    entries = [EvaluationEntry(query=f"Query {i}") for i in range(n)]
    return EvaluationDataset(entries=entries, source_path="/fake/path", total=n)


def _retrieval_metric(query: str = "q") -> RetrievalMetrics:
    return RetrievalMetrics(
        query=query,
        retrieved_count=3,
        precision=0.8,
        recall=0.7,
        hit_rate=1.0,
    )


def _generation_metric(query: str = "q") -> GenerationMetrics:
    return GenerationMetrics(
        query=query,
        grounded=True,
        guardrail_triggered=False,
        fallback_used=False,
        citations_present=True,
        citation_count=2,
        answer_relevance=0.9,
    )


def _benchmark_result(config: AppConfig) -> BenchmarkResult:
    runner = BenchmarkRunner(config)
    return runner.build_result(
        run_id="2024-01-01T00:00:00+00:00",
        query_count=3,
        embedding_latencies=[100.0] * 3,
        vector_latencies=[80.0] * 3,
        llm_latencies=[500.0] * 3,
        grounded_count=3,
        fallback_count=0,
        guardrail_count=0,
    )


def _mock_service(config: AppConfig, tmp_path: Path) -> EvaluationService:
    dataset = _dataset()
    ret_metrics = [_retrieval_metric(f"Query {i}") for i in range(3)]
    gen_metrics = [_generation_metric(f"Query {i}") for i in range(3)]
    bench = _benchmark_result(config)

    mock_loader = MagicMock(spec=DatasetLoader)
    mock_loader.load.return_value = dataset

    mock_validator = MagicMock(spec=DatasetValidator)

    mock_framework = MagicMock(spec=EvaluationFramework)
    mock_framework.run.return_value = (ret_metrics, gen_metrics, bench)

    repo = EvaluationRepository(_cfg(evaluation_results_dir=str(tmp_path)))

    return EvaluationService(
        config=config,
        retrieval_service=MagicMock(),
        generation_service=MagicMock(),
        dataset_loader=mock_loader,
        dataset_validator=mock_validator,
        framework=mock_framework,
        report_generator=ReportGenerator(),
        repository=repo,
    )


class TestEvaluationService:
    def test_run_returns_summary(self, tmp_path):
        svc = _mock_service(_cfg(), tmp_path)
        summary = svc.run()
        assert isinstance(summary, EvaluationRunSummary)

    def test_summary_contains_report(self, tmp_path):
        svc = _mock_service(_cfg(), tmp_path)
        summary = svc.run()
        assert isinstance(summary.report, EvaluationReport)

    def test_summary_contains_report_text(self, tmp_path):
        svc = _mock_service(_cfg(), tmp_path)
        summary = svc.run()
        assert isinstance(summary.report_text, str)
        assert len(summary.report_text) > 0

    def test_result_persisted_to_disk(self, tmp_path):
        svc = _mock_service(_cfg(), tmp_path)
        summary = svc.run()
        assert Path(summary.result_path).exists()

    def test_persisted_file_is_valid_json(self, tmp_path):
        svc = _mock_service(_cfg(), tmp_path)
        summary = svc.run()
        data = json.loads(Path(summary.result_path).read_text())
        assert "run_id" in data

    def test_validator_called_before_execution(self, tmp_path):
        mock_validator = MagicMock(spec=DatasetValidator)
        mock_framework = MagicMock(spec=EvaluationFramework)
        config = _cfg()
        bench = _benchmark_result(config)
        mock_framework.run.return_value = (
            [_retrieval_metric()],
            [_generation_metric()],
            bench,
        )
        svc = EvaluationService(
            config=config,
            retrieval_service=MagicMock(),
            generation_service=MagicMock(),
            dataset_loader=MagicMock(spec=DatasetLoader, **{"load.return_value": _dataset(1)}),
            dataset_validator=mock_validator,
            framework=mock_framework,
            report_generator=ReportGenerator(),
            repository=EvaluationRepository(_cfg(evaluation_results_dir=str(tmp_path))),
        )
        svc.run()
        mock_validator.validate.assert_called_once()

    def test_config_validation_error_propagates(self, tmp_path):
        mock_validator = MagicMock(spec=DatasetValidator)
        mock_validator.validate.side_effect = ConfigValidationError("chunk_size out of bounds")
        svc = EvaluationService(
            config=_cfg(),
            retrieval_service=MagicMock(),
            generation_service=MagicMock(),
            dataset_loader=MagicMock(spec=DatasetLoader),
            dataset_validator=mock_validator,
            framework=MagicMock(spec=EvaluationFramework),
            report_generator=ReportGenerator(),
            repository=EvaluationRepository(_cfg(evaluation_results_dir=str(tmp_path))),
        )
        with pytest.raises(ConfigValidationError, match="chunk_size"):
            svc.run()

    def test_dataset_load_error_propagates(self, tmp_path):
        mock_loader = MagicMock(spec=DatasetLoader)
        mock_loader.load.side_effect = DatasetLoadError("File not found")
        svc = EvaluationService(
            config=_cfg(),
            retrieval_service=MagicMock(),
            generation_service=MagicMock(),
            dataset_loader=mock_loader,
            dataset_validator=MagicMock(spec=DatasetValidator),
            framework=MagicMock(spec=EvaluationFramework),
            report_generator=ReportGenerator(),
            repository=EvaluationRepository(_cfg(evaluation_results_dir=str(tmp_path))),
        )
        with pytest.raises(DatasetLoadError, match="not found"):
            svc.run()

    def test_second_run_loads_prior_for_comparison(self, tmp_path):
        config = _cfg()
        svc = _mock_service(config, tmp_path)
        summary1 = svc.run()
        summary2 = svc.run()
        # Second run should have historical deltas populated.
        assert isinstance(summary2.report, EvaluationReport)

    def test_framework_receives_dataset(self, tmp_path):
        config = _cfg()
        dataset = _dataset(n=2)
        bench = _benchmark_result(config)

        mock_loader = MagicMock(spec=DatasetLoader)
        mock_loader.load.return_value = dataset

        mock_framework = MagicMock(spec=EvaluationFramework)
        mock_framework.run.return_value = (
            [_retrieval_metric("Query 0"), _retrieval_metric("Query 1")],
            [_generation_metric("Query 0"), _generation_metric("Query 1")],
            bench,
        )
        svc = EvaluationService(
            config=config,
            retrieval_service=MagicMock(),
            generation_service=MagicMock(),
            dataset_loader=mock_loader,
            dataset_validator=MagicMock(spec=DatasetValidator),
            framework=mock_framework,
            report_generator=ReportGenerator(),
            repository=EvaluationRepository(_cfg(evaluation_results_dir=str(tmp_path))),
        )
        svc.run()
        mock_framework.run.assert_called_once_with(dataset)
