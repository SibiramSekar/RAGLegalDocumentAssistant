"""Metadata prefilter construction for Atlas Vector Search.

Builds the ``filter`` expression embedded inside ``$vectorSearch`` so that
the HNSW candidate scan only traverses chunks that match the structural
metadata constraints.  Each filter dimension is gated by a feature flag in
``AppConfig`` and is only included when the caller supplies a non-trivial
value (i.e. not ``None`` and not the catch-all sentinel ``"ALL"``).

Reference: docs/retrieval/31_Prefiltering.md
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.core.config import AppConfig

logger = logging.getLogger(__name__)

_WILDCARD = "ALL"


@dataclass
class QueryFilter:
    """Caller-supplied filter parameters for a single retrieval request.

    Fields left as ``None`` (or set to ``"ALL"``) are excluded from the
    Atlas filter expression regardless of feature-flag settings.
    """

    jurisdiction: Optional[str] = None
    document_type: Optional[str] = None
    effective_date_from: Optional[str] = None
    effective_date_to: Optional[str] = None
    tags: Optional[List[str]] = field(default=None)


class PrefilterBuilder:
    """Dynamically constructs Atlas ``filter`` dicts from ``QueryFilter`` values.

    The returned dict is safe to pass directly to
    ``AtlasSearchConfig.get_aggregation_pipeline(filters=…)``.  Returns
    ``None`` when no filters apply so the search pipeline omits the
    ``filter`` key entirely (full-collection scan).
    """

    @staticmethod
    def build(
        query_filter: Optional[QueryFilter],
        config: AppConfig,
    ) -> Optional[Dict[str, Any]]:
        """Build an Atlas pre-filter expression.

        Args:
            query_filter: Caller-supplied filter values; ``None`` skips all.
            config: Feature-flag source.

        Returns:
            A dict of Atlas filter conditions, or ``None`` if no filters apply.
        """
        if query_filter is None:
            return None

        conditions: Dict[str, Any] = {}

        if config.enable_jurisdiction_filter:
            jur = query_filter.jurisdiction
            if jur and jur.upper() != _WILDCARD:
                conditions["metadata.jurisdiction"] = jur
                logger.debug("Jurisdiction filter applied: %s", jur)

        if config.enable_document_type_filter:
            doc_type = query_filter.document_type
            if doc_type and doc_type.upper() != _WILDCARD:
                conditions["metadata.document_type"] = doc_type
                logger.debug("Document type filter applied: %s", doc_type)

        if config.enable_date_filter:
            date_range = PrefilterBuilder._build_date_filter(query_filter)
            if date_range:
                conditions["metadata.effective_date"] = date_range

        if config.enable_tag_filter and query_filter.tags:
            conditions["metadata.tags"] = {"$in": query_filter.tags}
            logger.debug("Tag filter applied: %s", query_filter.tags)

        return conditions if conditions else None

    @staticmethod
    def _build_date_filter(
        query_filter: QueryFilter,
    ) -> Optional[Dict[str, str]]:
        """Construct an Atlas range filter for ``effective_date``."""
        date_filter: Dict[str, str] = {}
        if query_filter.effective_date_from:
            date_filter["$gte"] = query_filter.effective_date_from
        if query_filter.effective_date_to:
            date_filter["$lte"] = query_filter.effective_date_to
        return date_filter if date_filter else None
