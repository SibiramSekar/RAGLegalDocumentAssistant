"""Evaluation result persistence for the Legal RAG evaluation subsystem.

``EvaluationRepository`` persists and retrieves ``EvaluationRun`` objects
as JSON files in the directory given by ``config.evaluation_results_dir``.

Persistence is intentionally decoupled from evaluation logic:
switching to a database backend requires only reimplementing this class
without touching any other evaluation module.

File naming: ``{run_id}.json`` where ``run_id`` is an ISO-format timestamp.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from src.core.config import AppConfig
from src.evaluation.benchmark import BenchmarkResult

logger = logging.getLogger(__name__)


class EvaluationRepository:
    """Saves and loads evaluation runs from the filesystem.

    The storage directory is created on first write if it does not exist.
    All JSON files in the directory are treated as persisted evaluation runs.

    Args:
        config: Application configuration supplying ``evaluation_results_dir``.
    """

    _PROJECT_ROOT = Path(__file__).resolve().parents[2]

    def __init__(self, config: AppConfig) -> None:
        raw = config.evaluation_results_dir
        p = Path(raw)
        self._results_dir = p if p.is_absolute() else self._PROJECT_ROOT / p

    def save(self, run_id: str, data: dict) -> Path:
        """Persist an evaluation run dictionary to a JSON file.

        Args:
            run_id: The unique run identifier (used as the filename stem).
            data: A JSON-serialisable dict representing the full run.

        Returns:
            The path of the written file.
        """
        self._results_dir.mkdir(parents=True, exist_ok=True)
        safe_id = run_id.replace(":", "-").replace(" ", "_")
        file_path = self._results_dir / f"{safe_id}.json"
        with file_path.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, default=str)
        logger.info("Evaluation run saved: %s", file_path)
        return file_path

    def load_latest(self) -> Optional[dict]:
        """Load the most recently written evaluation run, if any.

        Returns:
            The run dict, or ``None`` if no runs exist yet.
        """
        files = sorted(self._results_dir.glob("*.json")) if self._results_dir.exists() else []
        if not files:
            return None
        latest = files[-1]
        with latest.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        logger.info("Loaded previous evaluation run: %s", latest)
        return data

    def load_all(self) -> List[dict]:
        """Load all persisted evaluation runs in chronological order.

        Returns:
            List of run dicts (oldest first).  Empty list when no runs exist.
        """
        if not self._results_dir.exists():
            return []
        files = sorted(self._results_dir.glob("*.json"))
        runs = []
        for f in files:
            with f.open("r", encoding="utf-8") as fh:
                runs.append(json.load(fh))
        return runs
