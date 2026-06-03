"""Retrieval subsystem for the Legal Document Assistant.

Entry point: ``RetrievalService`` — the single object that future generation
modules interact with.  All other classes in this package are internal
implementation details.
"""

from src.retrieval.service import RetrievalService

__all__ = ["RetrievalService"]
