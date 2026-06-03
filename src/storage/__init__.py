"""Storage subsystem for the Legal Document Assistant.

Public API re-exported from this package:
    StorageService  — primary entry point for all storage operations
    MongoDBClient   — connection management
"""

from src.storage.mongodb import MongoDBClient
from src.storage.service import StorageService

__all__ = ["MongoDBClient", "StorageService"]
