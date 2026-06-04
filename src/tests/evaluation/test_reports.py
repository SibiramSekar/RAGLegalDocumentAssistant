"""Tests for src/evaluation/reports.py."""

from __future__ import annotations

from typing import List

import pytest

from src.core.config import AppConfig
from src.evaluation.benchmark import BenchmarkResult, BenchmarkRunner
from src.evaluation.generation_metrics import GenerationMetrics
from src.evaluation.reports import AggregateStats, EvaluationReport, ReportGenerator
from src.evaluation.retrieval_metrics import RetrievalMetrics


def _cfg() -> AppConfig:
    return AppConfig(
        benchmark_latency_embedding_ms=300,
        benchmark_latency_vector_ms=150,
        benchmark_latency_llm_ms=2500,
        benchmark_grounding_accuracy=1.0,
        benchmark_cost_query_batch_size=100,
        test_sample_size=100,
        embedding_provider="voyage",
        embedding_model="voyage-law-2",
        llm_provider="gemini",
        model_name="gemini-1.5-flash",
        top_k=10,
        similarity_threshold=0.5,
        chunk_size=1000,
        chunk_overlap=200,
    )


def _benchmark_result(
    grounded: int = 10,
    fallback: int = 0,
    guardrail: int = 0,
    emb: float = 100.0,
    vec: float = 80.0,
    llm: float = 500.0,
) -> BenchmarkResult:
    runner = BenchmarkRunner(_cfg())
    return runner.build_result(
        run_id="2024-01-01T00:00:00+00:00",
        query_count=grounded + fallback + guardrail,
        embedding_latencies=[emb] * (grounded + fallback + guardrail),
        vector_latencies=[vec] * (grounded + fallback + guardrail),
        llm_latencies=[llm] * (grounded + fallback + guardrail),
        grounded_count=grounded,
        fallback_count=fallback,
        guardrail_count=guardrail,
    )


def _retrieval_metric(query: str = "q", precision: float = 0.8) -> RetrievalMetrics:
    return RetrievalMetrics(
        query=query,
        retrieved_count=5,
        precision=precision,
        recall=0.7,
        hit_rate=1.0,
    )


def _generation_metric(query: str = "q", grounded: bool = True) -> GenerationMetrics:
    return GenerationMetrics(
        query=query,
        grounded=grounded,
        guardrail_triggered=False,
        fallback_used=not grounded,
        citations_present=grounded,
        citation_count=2 if grounded else 0,
        answer_relevance=0.9,
    )


class TestAggregateStats:
    def test_from_values_computes_mean(self):
        stats = AggregateStats.from_values([0.2, 0.4, 0.6])
        assert stats.mean == pytest.approx(0.4)

    def test_from_values_computes_min_max(self):
        stats = AggregateStats.from_values([0.2, 0.4, 0.6])
        assert stats.minimum == pytest.approx(0.2)
        assert stats.maximum == pytest.approx(0.6)

    def test_from_empty_list_gives_none(self):
        stats = AggregateStats.from_values([])
        assert stats.mean is None
        assert stats.count == 0

    def test_count_matches_input_length(self):
        stats = AggregateStats.from_values([1.0, 2.0, 3.0])
        assert stats.count == 3


class TestReportGenerator:
    def test_generate_returns_evaluation_report(self):
        ret = [_retrieval_metric("q1"), _retrieval_metric("q2")]
        gen = [_generation_metric("q1"), _generation_metric("q2")]
        bench = _benchmark_result(grounded=2)
        report = ReportGenerator().generate("run-1", ret, gen, bench)
        assert isinstance(report, EvaluationReport)

    def test_report_query_count(self):
        ret = [_retrieval_metric(f"q{i}") for i in range(5)]
        gen = [_generation_metric(f"q{i}") for i in range(5)]
        bench = _benchmark_result(grounded=5)
        report = ReportGenerator().generate("run-1", ret, gen, bench)
        assert report.query_count == 5

    def test_retrieval_summary_contains_precision(self):
        ret = [_retrieval_metric("q1", precision=0.8)]
        gen = [_generation_metric("q1")]
        bench = _benchmark_result(grounded=1)
        report = ReportGenerator().generate("run-1", ret, gen, bench)
        assert "precision" in report.retrieval_summary
        assert report.retrieval_summary["precision"].mean == pytest.approx(0.8)

    def test_generation_summary_contains_grounding_rate(self):
        ret = [_retrieval_metric("q1")]
        gen = [_generation_metric("q1", grounded=True)]
        bench = _benchmark_result(grounded=1)
        report = ReportGenerator().generate("run-1", ret, gen, bench)
        assert report.generation_summary["grounding_rate"] == pytest.approx(1.0)

    def test_no_deltas_without_prior_run(self):
        ret = [_retrieval_metric("q1")]
        gen = [_generation_metric("q1")]
        bench = _benchmark_result(grounded=1)
        report = ReportGenerator().generate("run-1", ret, gen, bench, prior_benchmark=None)
        assert report.benchmark_deltas == []

    def test_deltas_computed_with_prior_run(self):
        prior = _benchmark_result(grounded=8, fallback=2, emb=200.0, vec=100.0, llm=1000.0)
        current_bench = _benchmark_result(grounded=10, emb=100.0, vec=80.0, llm=500.0)
        ret = [_retrieval_metric("q1")]
        gen = [_generation_metric("q1")]
        report = ReportGenerator().generate("run-2", ret, gen, current_bench, prior_benchmark=prior)
        assert len(report.benchmark_deltas) > 0

    def test_per_query_section_populated(self):
        ret = [_retrieval_metric("contract question")]
        gen = [_generation_metric("contract question")]
        bench = _benchmark_result(grounded=1)
        report = ReportGenerator().generate("run-1", ret, gen, bench)
        assert len(report.per_query) == 1
        assert report.per_query[0]["query"] == "contract question"

    def test_to_dict_is_json_serialisable(self):
        import json
        ret = [_retrieval_metric("q1")]
        gen = [_generation_metric("q1")]
        bench = _benchmark_result(grounded=1)
        report = ReportGenerator().generate("run-1", ret, gen, bench)
        d = ReportGenerator().to_dict(report)
        serialised = json.dumps(d)
        assert "run_id" in serialised

    def test_to_text_contains_run_id(self):
        ret = [_retrieval_metric("q1")]
        gen = [_generation_metric("q1")]
        bench = _benchmark_result(grounded=1)
        report = ReportGenerator().generate("special-run-123", ret, gen, bench)
        text = ReportGenerator().to_text(report)
        assert "special-run-123" in text

    def test_to_text_contains_benchmark_pass_fail(self):
        ret = [_retrieval_metric("q1")]
        gen = [_generation_metric("q1")]
        bench = _benchmark_result(grounded=1, emb=50.0, vec=50.0, llm=500.0)
        report = ReportGenerator().generate("run-1", ret, gen, bench)
        text = ReportGenerator().to_text(report)
        assert "PASS" in text or "FAIL" in text

    def test_no_ground_truth_metrics_shown_as_not_computed(self):
        no_gt = RetrievalMetrics(
            query="q",
            retrieved_count=3,
            precision=None,
            recall=None,
            hit_rate=None,
        )
        gen = [_generation_metric("q")]
        bench = _benchmark_result(grounded=1)
        report = ReportGenerator().generate("run-1", [no_gt], gen, bench)
        text = ReportGenerator().to_text(report)
        assert "not computed" in text
