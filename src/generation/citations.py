"""Citation generation for the Legal RAG pipeline.

Citation format is documented in docs/generation/43_Response_Formatting.md::

    [Source: EU_Data_Regulation.pdf, §Section 4(a), Page 12]

All citation behaviour is configuration-driven via ``AppConfig``:
  - ``enable_citations``   — master switch.
  - ``show_document_name`` — include the source filename.
  - ``show_section_name``  — include the section identifier (prefixed §).
  - ``show_page_number``   — include the page number.

The ``CitationEngine`` produces one ``CitationEntry`` per context chunk
and also renders the human-readable citation string.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from src.core.config import AppConfig
from src.retrieval.context_builder import ContextChunk, RetrievalContext

logger = logging.getLogger(__name__)


@dataclass
class CitationEntry:
    """Structured citation for a single context chunk.

    Attributes:
        chunk_index: 1-based position of the chunk in the context.
        document_name: Source filename (empty string if not shown).
        section_name: Section identifier (None if absent or not shown).
        page_number: Page number (0 if absent or not shown).
        formatted: The rendered citation string, e.g. ``[Source: doc.pdf, §s1, Page 2]``.
    """

    chunk_index: int
    document_name: str
    section_name: Optional[str]
    page_number: int
    formatted: str


class CitationEngine:
    """Builds citation strings from retrieval metadata.

    Args:
        config: Application configuration controlling citation visibility.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    def build_citations(self, context: RetrievalContext) -> List[CitationEntry]:
        """Generate a ``CitationEntry`` for each chunk in *context*.

        Returns an empty list when ``config.enable_citations`` is ``False``.

        Args:
            context: The retrieval context output.

        Returns:
            Ordered list of citation entries (same order as context chunks).
        """
        if not self._config.enable_citations:
            return []

        entries: List[CitationEntry] = []
        for i, chunk in enumerate(context.chunks, start=1):
            entry = self._build_entry(i, chunk)
            entries.append(entry)

        logger.debug("Citations built: %d entries", len(entries))
        return entries

    def _build_entry(self, index: int, chunk: ContextChunk) -> CitationEntry:
        doc_name = chunk.source_file if self._config.show_document_name else ""
        section = chunk.section_name if self._config.show_section_name else None
        page = chunk.page_number if self._config.show_page_number else 0

        formatted = self._render(doc_name, section, page)
        return CitationEntry(
            chunk_index=index,
            document_name=doc_name,
            section_name=section,
            page_number=page,
            formatted=formatted,
        )

    @staticmethod
    def _render(doc_name: str, section: Optional[str], page: int) -> str:
        """Render a citation string matching the documented format."""
        parts: List[str] = []
        if doc_name:
            parts.append(doc_name)
        if section:
            parts.append(f"§{section}")
        if page:
            parts.append(f"Page {page}")

        if not parts:
            return ""
        return f"[Source: {', '.join(parts)}]"
