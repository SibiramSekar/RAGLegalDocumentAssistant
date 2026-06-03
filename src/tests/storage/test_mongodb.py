"""Tests for src/storage/mongodb.py — connection management."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import mongomock

import src.storage.mongodb as mongo_module
from src.core.config import AppConfig
from src.storage.mongodb import MongoDBClient


@pytest.fixture(autouse=True)
def reset_singleton():
    """Ensure the singleton is reset before and after each test."""
    mongo_module._client = None
    yield
    mongo_module._client = None


def _config(uri: str = "mongodb://localhost:27017", db: str = "test_lda") -> AppConfig:
    cfg = AppConfig()
    cfg.mongodb_uri = uri
    cfg.mongodb_db_name = db
    return cfg


class TestGetClient:
    def test_returns_client_when_singleton_already_set(self):
        """If a client is injected into the singleton, get_client returns it."""
        fake_client = MagicMock()
        mongo_module._client = fake_client
        cfg = _config()
        result = MongoDBClient.get_client(cfg)
        assert result is fake_client

    def test_raises_when_uri_missing(self):
        cfg = AppConfig()
        cfg.mongodb_uri = None
        with pytest.raises(ValueError, match="MONGODB_URI"):
            MongoDBClient.get_client(cfg)

    def test_client_is_reused_on_second_call(self):
        """Second call with singleton already set returns same object."""
        fake_client = MagicMock()
        mongo_module._client = fake_client
        cfg = _config()
        assert MongoDBClient.get_client(cfg) is MongoDBClient.get_client(cfg)


class TestGetDatabase:
    def test_returns_database_with_correct_name(self):
        fake_db = MagicMock()
        fake_client = MagicMock()
        fake_client.__getitem__ = MagicMock(return_value=fake_db)
        mongo_module._client = fake_client
        cfg = _config(db="my_db")
        db = MongoDBClient.get_database(cfg)
        fake_client.__getitem__.assert_called_with("my_db")

    def test_raises_when_db_name_missing(self):
        fake_client = MagicMock()
        mongo_module._client = fake_client
        cfg = AppConfig()
        cfg.mongodb_uri = "mongodb://localhost:27017"
        cfg.mongodb_db_name = None
        with pytest.raises(ValueError, match="MONGODB_DB_NAME"):
            MongoDBClient.get_database(cfg)


class TestClose:
    def test_close_resets_singleton_to_none(self):
        fake_client = MagicMock()
        mongo_module._client = fake_client
        MongoDBClient.close()
        assert mongo_module._client is None

    def test_close_calls_close_on_client(self):
        fake_client = MagicMock()
        mongo_module._client = fake_client
        MongoDBClient.close()
        fake_client.close.assert_called_once()

    def test_close_is_idempotent_when_no_client(self):
        """Calling close() when no client exists should not raise."""
        mongo_module._client = None
        MongoDBClient.close()  # should not raise

    def test_double_close_does_not_raise(self):
        fake_client = MagicMock()
        mongo_module._client = fake_client
        MongoDBClient.close()
        MongoDBClient.close()  # second call should be a no-op


class TestPing:
    def test_ping_calls_admin_command(self):
        fake_client = MagicMock()
        mongo_module._client = fake_client
        cfg = _config()
        MongoDBClient.ping(cfg)
        fake_client.admin.command.assert_called_once_with("ping")

    def test_ping_raises_connection_failure_on_error(self):
        import pymongo.errors
        fake_client = MagicMock()
        fake_client.admin.command.side_effect = pymongo.errors.ConnectionFailure("down")
        mongo_module._client = fake_client
        cfg = _config()
        with pytest.raises(pymongo.errors.ConnectionFailure):
            MongoDBClient.ping(cfg)
