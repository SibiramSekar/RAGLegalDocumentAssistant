"""Tests for src/evaluation/repository.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.core.config import AppConfig
from src.evaluation.repository import EvaluationRepository


def _cfg(results_dir: str) -> AppConfig:
    return AppConfig(
        evaluation_results_dir=results_dir,
        similarity_threshold=0.5,
    )


class TestEvaluationRepository:
    def test_save_creates_file(self, tmp_path):
        repo = EvaluationRepository(_cfg(str(tmp_path)))
        saved = repo.save("2024-01-01T00:00:00+00:00", {"key": "value"})
        assert saved.exists()

    def test_save_file_contains_correct_data(self, tmp_path):
        repo = EvaluationRepository(_cfg(str(tmp_path)))
        data = {"run_id": "test-run", "query_count": 5}
        saved = repo.save("test-run", data)
        loaded = json.loads(saved.read_text())
        assert loaded["run_id"] == "test-run"
        assert loaded["query_count"] == 5

    def test_save_creates_directory_if_missing(self, tmp_path):
        nested = tmp_path / "a" / "b" / "results"
        repo = EvaluationRepository(_cfg(str(nested)))
        repo.save("run1", {"x": 1})
        assert nested.exists()

    def test_save_sanitises_colons_in_run_id(self, tmp_path):
        repo = EvaluationRepository(_cfg(str(tmp_path)))
        saved = repo.save("2024-01-01T12:30:00", {"x": 1})
        assert ":" not in saved.name

    def test_load_latest_returns_none_when_no_runs(self, tmp_path):
        empty = tmp_path / "no_runs"
        repo = EvaluationRepository(_cfg(str(empty)))
        assert repo.load_latest() is None

    def test_load_latest_returns_most_recent(self, tmp_path):
        repo = EvaluationRepository(_cfg(str(tmp_path)))
        repo.save("run-a", {"run_id": "run-a"})
        repo.save("run-b", {"run_id": "run-b"})
        latest = repo.load_latest()
        assert latest is not None
        assert latest["run_id"] == "run-b"

    def test_load_all_returns_empty_when_no_directory(self, tmp_path):
        missing = tmp_path / "nonexistent"
        repo = EvaluationRepository(_cfg(str(missing)))
        assert repo.load_all() == []

    def test_load_all_returns_all_runs_in_order(self, tmp_path):
        repo = EvaluationRepository(_cfg(str(tmp_path)))
        repo.save("run-1", {"run_id": "1"})
        repo.save("run-2", {"run_id": "2"})
        repo.save("run-3", {"run_id": "3"})
        all_runs = repo.load_all()
        assert len(all_runs) == 3

    def test_load_all_chronological_order(self, tmp_path):
        repo = EvaluationRepository(_cfg(str(tmp_path)))
        for i in range(3):
            repo.save(f"2024-01-0{i + 1}", {"seq": i})
        all_runs = repo.load_all()
        seqs = [r["seq"] for r in all_runs]
        assert seqs == sorted(seqs)

    def test_save_returns_path_object(self, tmp_path):
        repo = EvaluationRepository(_cfg(str(tmp_path)))
        result = repo.save("my-run", {})
        assert isinstance(result, Path)
