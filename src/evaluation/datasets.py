"""Dataset loading, schema validation, and configuration bounds verification.

Two responsibilities live here:

``DatasetLoader``
    Reads a JSON evaluation dataset from ``config.evaluation_dataset_path``.
    Each entry must contain a ``query`` string; ``expected_chunk_ids`` and
    ``expected_answer_keywords`` are optional and used by the metric calculators.

``DatasetValidator``
    Validates ``AppConfig`` parameter bounds before any evaluation run begins,
    as specified in docs/evaluation/52_Test_Datasets.md:

    1. Chunk size in [200, 4000].
    2. Chunk overlap in [0, 1000] and strictly less than chunk_size.
    3. Similarity threshold strictly inside (0.0, 1.0).
    4. Top-K in [1, 50].
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.config import AppConfig

logger = logging.getLogger(__name__)

_CHUNK_SIZE_MIN = 200
_CHUNK_SIZE_MAX = 4000
_OVERLAP_MIN = 0
_OVERLAP_MAX = 1000
_SIMILARITY_MIN = 0.0
_SIMILARITY_MAX = 1.0
_TOP_K_MIN = 1
_TOP_K_MAX = 50


@dataclass
class EvaluationEntry:
    """A single evaluation query with optional ground-truth annotations.

    Attributes:
        query: The natural-language question to run through the pipeline.
        expected_chunk_ids: Ground-truth chunk IDs for retrieval precision/recall.
        expected_answer_keywords: Keywords the generated answer should contain.
        metadata: Any extra fields present in the raw dataset record.
    """

    query: str
    expected_chunk_ids: List[str] = field(default_factory=list)
    expected_answer_keywords: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationDataset:
    """A loaded and validated evaluation dataset.

    Attributes:
        entries: The list of evaluation entries.
        source_path: The file the dataset was loaded from.
        total: Total number of entries.
    """

    entries: List[EvaluationEntry]
    source_path: str
    total: int


class DatasetLoadError(ValueError):
    """Raised when a dataset file cannot be loaded or is structurally invalid."""


class DatasetLoader:
    """Loads an evaluation dataset from a JSON file.

    The path is resolved from ``config.evaluation_dataset_path``.  Relative
    paths are resolved against the project root (two levels above this file).
    """

    _PROJECT_ROOT = Path(__file__).resolve().parents[2]

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    def load(self, path_override: Optional[str] = None) -> EvaluationDataset:
        """Load the evaluation dataset from disk.

        Args:
            path_override: Optional absolute or relative path.  When omitted,
                ``config.evaluation_dataset_path`` is used.

        Returns:
            A validated ``EvaluationDataset``.

        Raises:
            DatasetLoadError: If the file is missing, unreadable, or invalid.
        """
        raw_path = path_override or self._config.evaluation_dataset_path
        resolved = self._resolve(raw_path)

        if not resolved.exists():
            raise DatasetLoadError(f"Dataset file not found: {resolved}")

        try:
            with resolved.open("r", encoding="utf-8") as fh:
                raw: Any = json.load(fh)
        except json.JSONDecodeError as exc:
            raise DatasetLoadError(f"Invalid JSON in dataset {resolved}: {exc}") from exc

        if not isinstance(raw, list):
            raise DatasetLoadError(
                f"Dataset must be a JSON array of objects; got {type(raw).__name__}."
            )

        entries = [self._parse_entry(i, item) for i, item in enumerate(raw)]
        logger.info("Dataset loaded: %d entries from %s", len(entries), resolved)

        return EvaluationDataset(
            entries=entries,
            source_path=str(resolved),
            total=len(entries),
        )

    def _resolve(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else self._PROJECT_ROOT / p

    @staticmethod
    def _parse_entry(index: int, item: Any) -> EvaluationEntry:
        if not isinstance(item, dict):
            raise DatasetLoadError(
                f"Dataset entry at index {index} must be a JSON object; got {type(item).__name__}."
            )
        query = item.get("query", "")
        if not isinstance(query, str) or not query.strip():
            raise DatasetLoadError(
                f"Dataset entry at index {index} is missing a non-empty 'query' field."
            )
        return EvaluationEntry(
            query=query.strip(),
            expected_chunk_ids=list(item.get("expected_chunk_ids", [])),
            expected_answer_keywords=list(item.get("expected_answer_keywords", [])),
            metadata={k: v for k, v in item.items() if k not in {"query", "expected_chunk_ids", "expected_answer_keywords"}},
        )


class ConfigValidationError(ValueError):
    """Raised when an ``AppConfig`` value violates the documented bounds."""


class DatasetValidator:
    """Validates ``AppConfig`` parameter bounds prior to evaluation.

    Implements the four bound checks specified in
    docs/evaluation/52_Test_Datasets.md.  Raises ``ConfigValidationError``
    with a descriptive message for the first failing check.
    """

    def validate(self, config: AppConfig) -> None:
        """Run all bound checks against *config*.

        Args:
            config: The application configuration to validate.

        Raises:
            ConfigValidationError: On the first bound violation encountered.
        """
        self._check_chunk_size(config.chunk_size)
        self._check_chunk_overlap(config.chunk_overlap, config.chunk_size)
        self._check_similarity_threshold(config.similarity_threshold)
        self._check_top_k(config.top_k)
        logger.info("Configuration bounds validation passed.")

    @staticmethod
    def _check_chunk_size(chunk_size: int) -> None:
        if not (_CHUNK_SIZE_MIN <= chunk_size <= _CHUNK_SIZE_MAX):
            raise ConfigValidationError(
                f"chunk_size={chunk_size} is outside the valid range "
                f"[{_CHUNK_SIZE_MIN}, {_CHUNK_SIZE_MAX}]."
            )

    @staticmethod
    def _check_chunk_overlap(chunk_overlap: int, chunk_size: int) -> None:
        if not (_OVERLAP_MIN <= chunk_overlap <= _OVERLAP_MAX):
            raise ConfigValidationError(
                f"chunk_overlap={chunk_overlap} is outside the valid range "
                f"[{_OVERLAP_MIN}, {_OVERLAP_MAX}]."
            )
        if chunk_overlap >= chunk_size:
            raise ConfigValidationError(
                f"chunk_overlap={chunk_overlap} must be less than "
                f"chunk_size={chunk_size}."
            )

    @staticmethod
    def _check_similarity_threshold(threshold: float) -> None:
        if not (_SIMILARITY_MIN < threshold < _SIMILARITY_MAX):
            raise ConfigValidationError(
                f"similarity_threshold={threshold} must be strictly inside "
                f"({_SIMILARITY_MIN}, {_SIMILARITY_MAX})."
            )

    @staticmethod
    def _check_top_k(top_k: int) -> None:
        if not (_TOP_K_MIN <= top_k <= _TOP_K_MAX):
            raise ConfigValidationError(
                f"top_k={top_k} is outside the valid range "
                f"[{_TOP_K_MIN}, {_TOP_K_MAX}]."
            )
