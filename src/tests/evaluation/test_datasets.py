"""Tests for src/evaluation/datasets.py."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.core.config import AppConfig
from src.evaluation.datasets import (
    ConfigValidationError,
    DatasetLoadError,
    DatasetLoader,
    DatasetValidator,
    EvaluationDataset,
    EvaluationEntry,
)


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "similarity_threshold": 0.5,
        "top_k": 10,
        "evaluation_dataset_path": "data/evaluation/dataset.json",
        "evaluation_results_dir": "data/evaluation/results",
        "benchmark_latency_embedding_ms": 300,
        "benchmark_latency_vector_ms": 150,
        "benchmark_latency_llm_ms": 2500,
        "benchmark_grounding_accuracy": 1.0,
        "benchmark_cost_query_batch_size": 100,
        "test_sample_size": 100,
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


def _write_dataset(tmp_path: Path, data) -> str:
    p = tmp_path / "dataset.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return str(p)


class TestDatasetLoader:
    def test_loads_valid_dataset(self, tmp_path):
        path = _write_dataset(tmp_path, [{"query": "What is the penalty?"}])
        dataset = DatasetLoader(_cfg()).load(path_override=path)
        assert isinstance(dataset, EvaluationDataset)
        assert dataset.total == 1
        assert dataset.entries[0].query == "What is the penalty?"

    def test_loads_optional_fields(self, tmp_path):
        path = _write_dataset(tmp_path, [{
            "query": "Contract terms?",
            "expected_chunk_ids": ["c1", "c2"],
            "expected_answer_keywords": ["clause", "liability"],
        }])
        dataset = DatasetLoader(_cfg()).load(path_override=path)
        entry = dataset.entries[0]
        assert entry.expected_chunk_ids == ["c1", "c2"]
        assert entry.expected_answer_keywords == ["clause", "liability"]

    def test_loads_multiple_entries(self, tmp_path):
        data = [{"query": f"Query {i}"} for i in range(5)]
        path = _write_dataset(tmp_path, data)
        dataset = DatasetLoader(_cfg()).load(path_override=path)
        assert dataset.total == 5

    def test_raises_when_file_missing(self):
        with pytest.raises(DatasetLoadError, match="not found"):
            DatasetLoader(_cfg()).load(path_override="/nonexistent/path/dataset.json")

    def test_raises_on_invalid_json(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("not valid json {{{", encoding="utf-8")
        with pytest.raises(DatasetLoadError, match="Invalid JSON"):
            DatasetLoader(_cfg()).load(path_override=str(bad))

    def test_raises_when_root_is_not_list(self, tmp_path):
        path = _write_dataset(tmp_path, {"query": "single object, not array"})
        with pytest.raises(DatasetLoadError, match="JSON array"):
            DatasetLoader(_cfg()).load(path_override=path)

    def test_raises_when_entry_is_not_dict(self, tmp_path):
        path = _write_dataset(tmp_path, ["just a string"])
        with pytest.raises(DatasetLoadError, match="index 0"):
            DatasetLoader(_cfg()).load(path_override=path)

    def test_raises_when_query_missing(self, tmp_path):
        path = _write_dataset(tmp_path, [{"expected_chunk_ids": ["c1"]}])
        with pytest.raises(DatasetLoadError, match="'query'"):
            DatasetLoader(_cfg()).load(path_override=path)

    def test_raises_when_query_is_blank(self, tmp_path):
        path = _write_dataset(tmp_path, [{"query": "   "}])
        with pytest.raises(DatasetLoadError, match="'query'"):
            DatasetLoader(_cfg()).load(path_override=path)

    def test_extra_metadata_preserved(self, tmp_path):
        path = _write_dataset(tmp_path, [{"query": "Q", "jurisdiction": "EU"}])
        dataset = DatasetLoader(_cfg()).load(path_override=path)
        assert dataset.entries[0].metadata.get("jurisdiction") == "EU"

    def test_source_path_populated(self, tmp_path):
        path = _write_dataset(tmp_path, [{"query": "Q"}])
        dataset = DatasetLoader(_cfg()).load(path_override=path)
        assert dataset.source_path == path


class TestDatasetValidator:
    def _valid_cfg(self, **overrides) -> AppConfig:
        return _cfg(**overrides)

    def test_valid_config_passes(self):
        DatasetValidator().validate(self._valid_cfg())

    # --- chunk_size bounds ---

    def test_chunk_size_at_min_passes(self):
        DatasetValidator().validate(self._valid_cfg(chunk_size=200, chunk_overlap=0))

    def test_chunk_size_at_max_passes(self):
        DatasetValidator().validate(self._valid_cfg(chunk_size=4000, chunk_overlap=100))

    def test_chunk_size_below_min_fails(self):
        with pytest.raises(ConfigValidationError, match="chunk_size"):
            DatasetValidator().validate(self._valid_cfg(chunk_size=199))

    def test_chunk_size_above_max_fails(self):
        with pytest.raises(ConfigValidationError, match="chunk_size"):
            DatasetValidator().validate(self._valid_cfg(chunk_size=4001, chunk_overlap=100))

    # --- chunk_overlap bounds ---

    def test_overlap_at_zero_passes(self):
        DatasetValidator().validate(self._valid_cfg(chunk_overlap=0))

    def test_overlap_at_max_passes(self):
        DatasetValidator().validate(self._valid_cfg(chunk_size=1500, chunk_overlap=1000))

    def test_overlap_below_zero_fails(self):
        with pytest.raises(ConfigValidationError, match="chunk_overlap"):
            DatasetValidator().validate(self._valid_cfg(chunk_overlap=-1))

    def test_overlap_above_1000_fails(self):
        with pytest.raises(ConfigValidationError, match="chunk_overlap"):
            DatasetValidator().validate(self._valid_cfg(chunk_size=1500, chunk_overlap=1001))

    def test_overlap_equal_to_chunk_size_fails(self):
        with pytest.raises(ConfigValidationError, match="less than"):
            DatasetValidator().validate(self._valid_cfg(chunk_size=500, chunk_overlap=500))

    def test_overlap_greater_than_chunk_size_fails(self):
        with pytest.raises(ConfigValidationError, match="less than"):
            DatasetValidator().validate(self._valid_cfg(chunk_size=500, chunk_overlap=600))

    # --- similarity_threshold bounds (open interval) ---

    def test_threshold_valid_passes(self):
        DatasetValidator().validate(self._valid_cfg(similarity_threshold=0.5))

    def test_threshold_at_zero_fails(self):
        with pytest.raises(ConfigValidationError, match="similarity_threshold"):
            DatasetValidator().validate(self._valid_cfg(similarity_threshold=0.0))

    def test_threshold_at_one_fails(self):
        with pytest.raises(ConfigValidationError, match="similarity_threshold"):
            DatasetValidator().validate(self._valid_cfg(similarity_threshold=1.0))

    def test_threshold_near_zero_passes(self):
        DatasetValidator().validate(self._valid_cfg(similarity_threshold=0.001))

    def test_threshold_near_one_passes(self):
        DatasetValidator().validate(self._valid_cfg(similarity_threshold=0.999))

    # --- top_k bounds ---

    def test_top_k_at_min_passes(self):
        DatasetValidator().validate(self._valid_cfg(top_k=1))

    def test_top_k_at_max_passes(self):
        DatasetValidator().validate(self._valid_cfg(top_k=50))

    def test_top_k_below_min_fails(self):
        with pytest.raises(ConfigValidationError, match="top_k"):
            DatasetValidator().validate(self._valid_cfg(top_k=0))

    def test_top_k_above_max_fails(self):
        with pytest.raises(ConfigValidationError, match="top_k"):
            DatasetValidator().validate(self._valid_cfg(top_k=51))
