"""MongoDB Atlas connection management.

Provides a singleton-safe client that is reused across the process lifetime.
All connection parameters are read from AppConfig.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

import pymongo
from pymongo import MongoClient
from pymongo.database import Database

from src.core.config import AppConfig

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_client: Optional[MongoClient] = None  # type: ignore[type-arg]


class MongoDBClient:
    """Manages the singleton MongoClient and exposes database access."""

    @staticmethod
    def get_client(config: AppConfig) -> MongoClient:  # type: ignore[type-arg]
        """Return the shared MongoClient, creating it on first call."""
        global _client
        if _client is None:
            with _lock:
                if _client is None:
                    if not config.mongodb_uri:
                        raise ValueError(
                            "MONGODB_URI is not set. "
                            "Add it to config/.env or set the environment variable."
                        )
                    logger.info(
                        "Creating MongoDB client (environment=%s)", config.environment
                    )
                    _client = MongoClient(
                        config.mongodb_uri,
                        serverSelectionTimeoutMS=5000,
                        connectTimeoutMS=5000,
                        socketTimeoutMS=30000,
                    )
        return _client

    @staticmethod
    def get_database(config: AppConfig) -> Database:  # type: ignore[type-arg]
        """Return the configured database object."""
        client = MongoDBClient.get_client(config)
        if not config.mongodb_db_name:
            raise ValueError(
                "MONGODB_DB_NAME is not set. "
                "Add it to config/.env or set the environment variable."
            )
        return client[config.mongodb_db_name]

    @staticmethod
    def ping(config: AppConfig) -> None:
        """Verify connectivity; raises ConnectionFailure if the server is unreachable."""
        client = MongoDBClient.get_client(config)
        try:
            client.admin.command("ping")
            logger.debug("MongoDB ping successful")
        except pymongo.errors.ConnectionFailure as exc:
            raise pymongo.errors.ConnectionFailure(
                f"MongoDB health check failed: {exc}"
            ) from exc

    @staticmethod
    def close() -> None:
        """Close the shared client and reset the singleton.

        Safe to call multiple times; subsequent calls are no-ops.
        """
        global _client
        with _lock:
            if _client is not None:
                logger.info("Closing MongoDB client")
                _client.close()
                _client = None
