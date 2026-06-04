"""Tests for src/retrieval/repository.py"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.core.config import AppConfig
from src.retrieval.repository import RetrievalRepository


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "chunks_collection_name": "chunks",
        "documents_collection_name": "documents",
        "logs_collection_name": "logs",
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


class TestRetrievalRepository:
    def test_chunks_collection_property_returns_collection(self):
        mock_db = MagicMock()
        mock_col = MagicMock()
        mock_db.__getitem__.return_value = mock_col
        with patch(
            "src.retrieval.repository.CollectionManager.get_chunks_collection",
            return_value=mock_col,
        ):
            repo = RetrievalRepository(mock_db, _cfg())
        assert repo.chunks_collection is mock_col

    def test_chunks_collection_name_from_config(self):
        mock_db = MagicMock()
        captured = {}

        def fake_get_chunks(db, config):
            captured["name"] = config.chunks_collection_name
            return MagicMock()

        with patch(
            "src.retrieval.repository.CollectionManager.get_chunks_collection",
            side_effect=fake_get_chunks,
        ):
            RetrievalRepository(mock_db, _cfg(chunks_collection_name="my_chunks"))

        assert captured["name"] == "my_chunks"

    def test_does_not_expose_write_methods(self):
        mock_db = MagicMock()
        with patch(
            "src.retrieval.repository.CollectionManager.get_chunks_collection",
            return_value=MagicMock(),
        ):
            repo = RetrievalRepository(mock_db, _cfg())
        # Retrieval repository must not have insert/update/delete methods.
        assert not hasattr(repo, "save")
        assert not hasattr(repo, "insert")
        assert not hasattr(repo, "delete")
        assert not hasattr(repo, "update")
