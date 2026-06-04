"""Generation subsystem for the Legal Document Assistant.

Entry point: ``GenerationService`` — the single object that callers
interact with.  All other classes in this package are internal
implementation details.
"""

from src.generation.service import GenerationService
from src.generation.orchestrator import GenerationResult

__all__ = ["GenerationService", "GenerationResult"]
