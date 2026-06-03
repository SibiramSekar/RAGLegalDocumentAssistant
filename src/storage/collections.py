"""Collection initialisation for the Legal Document Assistant storage layer.

Each collection corresponds to a name defined in AppConfig (sourced from config.json).
All collection access goes through this module so collection names are never hardcoded
in repositories or services.
"""

from __future__ import annotations

import logging

from pymongo.collection import Collection
from pymongo.database import Database

from src.core.config import AppConfig

logger = logging.getLogger(__name__)


class CollectionManager:
    """Provides typed accessors for each MongoDB collection."""

    @staticmethod
    def get_documents_collection(db: Database, config: AppConfig) -> Collection:  # type: ignore[type-arg]
        """Return the documents collection."""
        return db[config.documents_collection_name]

    @staticmethod
    def get_chunks_collection(db: Database, config: AppConfig) -> Collection:  # type: ignore[type-arg]
        """Return the chunks collection (primary vector search target)."""
        return db[config.chunks_collection_name]

    @staticmethod
    def get_logs_collection(db: Database, config: AppConfig) -> Collection:  # type: ignore[type-arg]
        """Return the logs collection for audit records."""
        return db[config.logs_collection_name]

    @staticmethod
    def initialise_all(db: Database, config: AppConfig) -> None:
        """Ensure all required collections exist; idempotent.

        MongoDB creates collections lazily on first insert, but calling this
        explicitly at startup makes collection existence verifiable and allows
        future schema validation options to be attached here.
        """
        existing = set(db.list_collection_names())
        for name in (
            config.documents_collection_name,
            config.chunks_collection_name,
            config.logs_collection_name,
        ):
            if name not in existing:
                db.create_collection(name)
                logger.info("Created collection: %s", name)
            else:
                logger.debug("Collection already exists: %s", name)
