"""Evaluation subsystem for the Legal Document Assistant RAG pipeline.

Public API:
    EvaluationService — single entry point for running full evaluation suites.
"""

from src.evaluation.service import EvaluationService

__all__ = ["EvaluationService"]
