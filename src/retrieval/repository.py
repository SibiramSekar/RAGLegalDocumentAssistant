"""Retrieval repository — read-only MongoDB access for the retrieval layer.

The retrieval subsystem reads from the ``chunks`` collection built by the
storage layer (Phase 2).  It never writes to MongoDB; all write operations
remain in ``src/storage/repository.py``.

This thin wrapper keeps retrieval code decoupled from pymongo primitives and
makes the collection dependency injectable for testing.
"""

from __future__ import annotations

import logging

from pymongo.collection import Collection
from pymongo.database import Database

from src.core.config import AppConfig
from src.storage.collections import CollectionManager

logger = logging.getLogger(__name__)


class RetrievalRepository:
    """Provides read-only access to the chunks collection.

    Callers should pass the ``Collection`` object to
    ``AtlasVectorSearchExecutor`` and ``HybridSearchExecutor`` rather than
    querying through this repository directly.  ``RetrievalRepository`` exists
    to centralise collection resolution and to keep test seams clean.
    """

    def __init__(self, db: Database, config: AppConfig) -> None:  # type: ignore[type-arg]
        self._chunks_col: Collection = CollectionManager.get_chunks_collection(  # type: ignore[type-arg]
            db, config
        )
        logger.debug(
            "RetrievalRepository initialised: collection=%s", config.chunks_collection_name
        )

    @property
    def chunks_collection(self) -> Collection:  # type: ignore[type-arg]
        """Return the pymongo Collection object for the chunks collection."""
        return self._chunks_col
