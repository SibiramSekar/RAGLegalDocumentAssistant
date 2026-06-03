"""Tests for src/retrieval/prefilter.py"""

from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.retrieval.prefilter import PrefilterBuilder, QueryFilter


def _cfg(**kwargs) -> AppConfig:
    defaults = {
        "enable_jurisdiction_filter": True,
        "enable_document_type_filter": True,
        "enable_date_filter": True,
        "enable_tag_filter": True,
    }
    defaults.update(kwargs)
    return AppConfig(**defaults)


class TestPrefilterBuilderNoneFilter:
    def test_none_query_filter_returns_none(self):
        result = PrefilterBuilder.build(None, _cfg())
        assert result is None


class TestPrefilterBuilderEmptyFilter:
    def test_empty_query_filter_returns_none(self):
        result = PrefilterBuilder.build(QueryFilter(), _cfg())
        assert result is None

    def test_all_sentinel_jurisdiction_returns_none(self):
        result = PrefilterBuilder.build(QueryFilter(jurisdiction="ALL"), _cfg())
        assert result is None

    def test_lowercase_all_sentinel_jurisdiction_returns_none(self):
        result = PrefilterBuilder.build(QueryFilter(jurisdiction="all"), _cfg())
        assert result is None


class TestJurisdictionFilter:
    def test_jurisdiction_added_when_enabled_and_set(self):
        result = PrefilterBuilder.build(
            QueryFilter(jurisdiction="EU"), _cfg(enable_jurisdiction_filter=True)
        )
        assert result is not None
        assert result["metadata.jurisdiction"] == "EU"

    def test_jurisdiction_skipped_when_flag_disabled(self):
        result = PrefilterBuilder.build(
            QueryFilter(jurisdiction="EU"), _cfg(enable_jurisdiction_filter=False)
        )
        assert result is None or "metadata.jurisdiction" not in result

    def test_jurisdiction_skipped_when_none(self):
        result = PrefilterBuilder.build(
            QueryFilter(jurisdiction=None), _cfg(enable_jurisdiction_filter=True)
        )
        assert result is None or "metadata.jurisdiction" not in (result or {})


class TestDocumentTypeFilter:
    def test_document_type_added_when_enabled_and_set(self):
        result = PrefilterBuilder.build(
            QueryFilter(document_type="Contract"),
            _cfg(enable_document_type_filter=True),
        )
        assert result is not None
        assert result["metadata.document_type"] == "Contract"

    def test_document_type_skipped_when_flag_disabled(self):
        result = PrefilterBuilder.build(
            QueryFilter(document_type="Contract"),
            _cfg(enable_document_type_filter=False),
        )
        assert result is None or "metadata.document_type" not in (result or {})

    def test_all_sentinel_doc_type_skipped(self):
        result = PrefilterBuilder.build(
            QueryFilter(document_type="ALL"), _cfg()
        )
        assert result is None or "metadata.document_type" not in (result or {})


class TestDateFilter:
    def test_date_from_added(self):
        result = PrefilterBuilder.build(
            QueryFilter(effective_date_from="2023-01-01"),
            _cfg(enable_date_filter=True),
        )
        assert result is not None
        assert result["metadata.effective_date"]["$gte"] == "2023-01-01"

    def test_date_to_added(self):
        result = PrefilterBuilder.build(
            QueryFilter(effective_date_to="2024-12-31"),
            _cfg(enable_date_filter=True),
        )
        assert result is not None
        assert result["metadata.effective_date"]["$lte"] == "2024-12-31"

    def test_date_range_added(self):
        result = PrefilterBuilder.build(
            QueryFilter(effective_date_from="2023-01-01", effective_date_to="2024-12-31"),
            _cfg(enable_date_filter=True),
        )
        assert result is not None
        assert "$gte" in result["metadata.effective_date"]
        assert "$lte" in result["metadata.effective_date"]

    def test_date_filter_skipped_when_flag_disabled(self):
        result = PrefilterBuilder.build(
            QueryFilter(effective_date_from="2023-01-01"),
            _cfg(enable_date_filter=False),
        )
        assert result is None or "metadata.effective_date" not in (result or {})


class TestTagFilter:
    def test_tags_added_when_enabled_and_set(self):
        result = PrefilterBuilder.build(
            QueryFilter(tags=["GDPR", "privacy"]),
            _cfg(enable_tag_filter=True),
        )
        assert result is not None
        assert result["metadata.tags"] == {"$in": ["GDPR", "privacy"]}

    def test_tags_skipped_when_flag_disabled(self):
        result = PrefilterBuilder.build(
            QueryFilter(tags=["GDPR"]),
            _cfg(enable_tag_filter=False),
        )
        assert result is None or "metadata.tags" not in (result or {})

    def test_empty_tags_skipped(self):
        result = PrefilterBuilder.build(
            QueryFilter(tags=[]), _cfg(enable_tag_filter=True)
        )
        assert result is None or "metadata.tags" not in (result or {})


class TestCombinedFilters:
    def test_multiple_filters_combined(self):
        result = PrefilterBuilder.build(
            QueryFilter(jurisdiction="US", document_type="Statute"),
            _cfg(),
        )
        assert result is not None
        assert "metadata.jurisdiction" in result
        assert "metadata.document_type" in result

    def test_all_filters_combined(self):
        result = PrefilterBuilder.build(
            QueryFilter(
                jurisdiction="EU",
                document_type="Contract",
                effective_date_from="2020-01-01",
                tags=["GDPR"],
            ),
            _cfg(),
        )
        assert result is not None
        assert len(result) == 4
