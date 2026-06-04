"""Report generation for the evaluation subsystem.

``EvaluationReport`` is a structured summary of a complete evaluation run,
including per-query retrieval and generation metrics, aggregate statistics,
benchmark pass/fail assessments, and a historical delta vs. a prior run.

``ReportGenerator`` assembles a report from the metric and benchmark data
collected during an evaluation run and produces both a structured dict
(suitable for JSON serialisation) and a human-readable text summary.

Reports are separate from evaluation execution — ``ReportGenerator`` never
calls the pipeline.  It operates only on already-computed metric objects.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from src.evaluation.benchmark import BenchmarkComparator, BenchmarkDelta, BenchmarkResult
from src.evaluation.generation_metrics import GenerationMetrics
from src.evaluation.retrieval_metrics import RetrievalMetrics

logger = logging.getLogger(__name__)


@dataclass
class AggregateStats:
    """Aggregate (mean / min / max) for a collection of numeric values.

    Attributes:
        mean: Arithmetic mean.  ``None`` when no values are provided.
        minimum: Minimum value.  ``None`` when no values are provided.
        maximum: Maximum value.  ``None`` when no values are provided.
        count: Number of data points.
    """

    mean: Optional[float]
    minimum: Optional[float]
    maximum: Optional[float]
    count: int

    @classmethod
    def from_values(cls, values: List[float]) -> "AggregateStats":
        if not values:
            return cls(mean=None, minimum=None, maximum=None, count=0)
        return cls(
            mean=statistics.mean(values),
            minimum=min(values),
            maximum=max(values),
            count=len(values),
        )


@dataclass
class EvaluationReport:
    """Complete evaluation report for a single run.

    Attributes:
        run_id: Unique identifier matching the persisted result file.
        config_snapshot: Key configuration parameters for reproducibility.
        query_count: Total queries evaluated.
        retrieval_summary: Aggregate retrieval metric statistics.
        generation_summary: Aggregate generation metric statistics.
        benchmark_result: Full benchmark timing and grounding measurements.
        benchmark_deltas: Historical deltas vs. the previous run.  Empty
            when no prior run exists.
        per_query: Per-query metric details.
    """

    run_id: str
    config_snapshot: Dict[str, Any]
    query_count: int
    retrieval_summary: Dict[str, AggregateStats]
    generation_summary: Dict[str, Any]
    benchmark_result: BenchmarkResult
    benchmark_deltas: List[BenchmarkDelta]
    per_query: List[Dict[str, Any]] = field(default_factory=list)


class ReportGenerator:
    """Assembles ``EvaluationReport`` objects from metric data.

    Does not execute the pipeline.  Receives already-computed metric lists
    and a benchmark result, then produces structured summaries and
    human-readable text.
    """

    def generate(
        self,
        run_id: str,
        retrieval_metrics: List[RetrievalMetrics],
        generation_metrics: List[GenerationMetrics],
        benchmark_result: BenchmarkResult,
        prior_benchmark: Optional[BenchmarkResult] = None,
    ) -> EvaluationReport:
        """Build an ``EvaluationReport`` from evaluation data.

        Args:
            run_id: Unique identifier for this run.
            retrieval_metrics: Per-query retrieval metric objects.
            generation_metrics: Per-query generation metric objects.
            benchmark_result: The benchmark result for this run.
            prior_benchmark: Previous benchmark run for historical comparison.
                Pass ``None`` when no prior run is available.

        Returns:
            A complete ``EvaluationReport``.
        """
        retrieval_summary = self._summarise_retrieval(retrieval_metrics)
        generation_summary = self._summarise_generation(generation_metrics)

        deltas: List[BenchmarkDelta] = []
        if prior_benchmark is not None:
            deltas = BenchmarkComparator().compare(prior_benchmark, benchmark_result)

        per_query = self._build_per_query(retrieval_metrics, generation_metrics)

        report = EvaluationReport(
            run_id=run_id,
            config_snapshot=benchmark_result.config_snapshot,
            query_count=len(retrieval_metrics),
            retrieval_summary=retrieval_summary,
            generation_summary=generation_summary,
            benchmark_result=benchmark_result,
            benchmark_deltas=deltas,
            per_query=per_query,
        )
        logger.info(
            "Evaluation report generated: run_id=%s queries=%d",
            run_id,
            report.query_count,
        )
        return report

    def to_dict(self, report: EvaluationReport) -> Dict[str, Any]:
        """Serialise *report* to a JSON-compatible dictionary."""
        return {
            "run_id": report.run_id,
            "config_snapshot": report.config_snapshot,
            "query_count": report.query_count,
            "retrieval_summary": {
                k: asdict(v) for k, v in report.retrieval_summary.items()
            },
            "generation_summary": report.generation_summary,
            "benchmark": self._serialise_benchmark(report.benchmark_result),
            "benchmark_deltas": [asdict(d) for d in report.benchmark_deltas],
            "per_query": report.per_query,
        }

    def to_text(self, report: EvaluationReport) -> str:
        """Produce a human-readable plain-text summary of *report*."""
        lines = [
            f"=== Evaluation Report — Run: {report.run_id} ===",
            f"Queries evaluated: {report.query_count}",
            "",
            "--- Retrieval Summary ---",
        ]

        for metric_name, stats in report.retrieval_summary.items():
            if stats.mean is not None:
                lines.append(
                    f"  {metric_name}: mean={stats.mean:.3f} "
                    f"min={stats.minimum:.3f} max={stats.maximum:.3f} "
                    f"(n={stats.count})"
                )
            else:
                lines.append(f"  {metric_name}: no ground truth — not computed")

        lines.append("")
        lines.append("--- Generation Summary ---")
        for k, v in report.generation_summary.items():
            lines.append(f"  {k}: {v}")

        lines.append("")
        lines.append("--- Benchmark Latency ---")
        for m in report.benchmark_result.latency_measurements:
            status = "PASS" if m.passed else "FAIL"
            lines.append(
                f"  [{status}] {m.stage}: avg={m.elapsed_ms:.1f}ms "
                f"(target<={m.target_ms}ms)"
            )

        grounding_status = "PASS" if report.benchmark_result.grounding_passed else "FAIL"
        lines.append(
            f"  [{grounding_status}] grounding_accuracy: "
            f"{report.benchmark_result.grounding_accuracy:.1%} "
            f"(target={report.benchmark_result.config_snapshot.get('benchmark_grounding_accuracy', 1.0):.1%})"
        )

        if report.benchmark_deltas:
            lines.append("")
            lines.append("--- Historical Deltas vs. Prior Run ---")
            for delta in report.benchmark_deltas:
                direction = "▲" if delta.improved else "▼"
                lines.append(
                    f"  {direction} {delta.metric}: "
                    f"{delta.baseline_value:.3f} → {delta.current_value:.3f} "
                    f"(Δ={delta.delta:+.3f})"
                )

        return "\n".join(lines)

    @staticmethod
    def _summarise_retrieval(
        metrics: List[RetrievalMetrics],
    ) -> Dict[str, AggregateStats]:
        precisions = [m.precision for m in metrics if m.precision is not None]
        recalls = [m.recall for m in metrics if m.recall is not None]
        hit_rates = [m.hit_rate for m in metrics if m.hit_rate is not None]
        return {
            "precision": AggregateStats.from_values(precisions),
            "recall": AggregateStats.from_values(recalls),
            "hit_rate": AggregateStats.from_values(hit_rates),
        }

    @staticmethod
    def _summarise_generation(metrics: List[GenerationMetrics]) -> Dict[str, Any]:
        if not metrics:
            return {}
        total = len(metrics)
        grounded = sum(1 for m in metrics if m.grounded)
        guardrails = sum(1 for m in metrics if m.guardrail_triggered)
        fallbacks = sum(1 for m in metrics if m.fallback_used)
        citations = sum(1 for m in metrics if m.citations_present)
        relevances = [m.answer_relevance for m in metrics if m.answer_relevance is not None]
        return {
            "total_queries": total,
            "grounded_count": grounded,
            "grounding_rate": grounded / total if total > 0 else 0.0,
            "guardrail_triggered_count": guardrails,
            "fallback_used_count": fallbacks,
            "citations_present_count": citations,
            "mean_answer_relevance": (
                statistics.mean(relevances) if relevances else None
            ),
        }

    @staticmethod
    def _build_per_query(
        retrieval_metrics: List[RetrievalMetrics],
        generation_metrics: List[GenerationMetrics],
    ) -> List[Dict[str, Any]]:
        gen_by_query = {m.query: m for m in generation_metrics}
        rows = []
        for rm in retrieval_metrics:
            gm = gen_by_query.get(rm.query)
            row: Dict[str, Any] = {
                "query": rm.query,
                "retrieved_count": rm.retrieved_count,
                "precision": rm.precision,
                "recall": rm.recall,
                "hit_rate": rm.hit_rate,
            }
            if gm is not None:
                row.update({
                    "grounded": gm.grounded,
                    "guardrail_triggered": gm.guardrail_triggered,
                    "fallback_used": gm.fallback_used,
                    "citations_present": gm.citations_present,
                    "citation_count": gm.citation_count,
                    "answer_relevance": gm.answer_relevance,
                })
            rows.append(row)
        return rows

    @staticmethod
    def _serialise_benchmark(result: BenchmarkResult) -> Dict[str, Any]:
        def _avg(values: List[float]) -> Optional[float]:
            return sum(values) / len(values) if values else None

        return {
            "run_id": result.run_id,
            "query_count": result.query_count,
            "grounding_accuracy": result.grounding_accuracy,
            "grounding_passed": result.grounding_passed,
            "grounded_count": result.grounded_count,
            "fallback_count": result.fallback_count,
            "guardrail_count": result.guardrail_count,
            "avg_embedding_latency_ms": _avg(result.embedding_latency),
            "avg_vector_latency_ms": _avg(result.vector_latency),
            "avg_llm_latency_ms": _avg(result.llm_latency),
            "latency_measurements": [asdict(m) for m in result.latency_measurements],
            "config_snapshot": result.config_snapshot,
        }
