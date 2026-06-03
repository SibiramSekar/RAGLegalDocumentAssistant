"""Tests for src/storage/atlas_search.py — index definition and pipeline construction."""

from __future__ import annotations

import pytest

from src.core.config import AppConfig
from src.storage.atlas_search import AtlasSearchConfig


@pytest.fixture
def config() -> AppConfig:
    cfg = AppConfig()
    cfg.embedding_dimensions = 1024
    cfg.vector_index_name = "vector_index"
    cfg.top_k = 10
    return cfg


class TestGetVectorSearchIndexDefinition:
    def test_returns_dict(self, config):
        result = AtlasSearchConfig.get_vector_search_index_definition(config)
        assert isinstance(result, dict)

    def test_name_matches_config(self, config):
        result = AtlasSearchConfig.get_vector_search_index_definition(config)
        assert result["name"] == "vector_index"

    def test_num_dimensions_matches_config(self, config):
        result = AtlasSearchConfig.get_vector_search_index_definition(config)
        vector_field = result["definition"]["fields"][0]
        assert vector_field["numDimensions"] == 1024

    def test_similarity_is_cosine(self, config):
        result = AtlasSearchConfig.get_vector_search_index_definition(config)
        vector_field = result["definition"]["fields"][0]
        assert vector_field["similarity"] == "cosine"

    def test_filter_fields_present(self, config):
        result = AtlasSearchConfig.get_vector_search_index_definition(config)
        paths = [f["path"] for f in result["definition"]["fields"] if f["type"] == "filter"]
        assert "metadata.jurisdiction" in paths
        assert "metadata.document_type" in paths

    def test_dimension_adapts_to_config(self, config):
        for dim in (256, 512, 768, 1024):
            config.embedding_dimensions = dim
            result = AtlasSearchConfig.get_vector_search_index_definition(config)
            assert result["definition"]["fields"][0]["numDimensions"] == dim


class TestGetAggregationPipeline:
    def test_returns_list_with_two_stages(self, config):
        pipeline = AtlasSearchConfig.get_aggregation_pipeline(
            query_vector=[0.0] * 1024, config=config
        )
        assert len(pipeline) == 2

    def test_first_stage_is_vector_search(self, config):
        pipeline = AtlasSearchConfig.get_aggregation_pipeline(
            query_vector=[0.0] * 1024, config=config
        )
        assert "$vectorSearch" in pipeline[0]

    def test_second_stage_is_project(self, config):
        pipeline = AtlasSearchConfig.get_aggregation_pipeline(
            query_vector=[0.0] * 1024, config=config
        )
        assert "$project" in pipeline[1]

    def test_project_includes_score(self, config):
        pipeline = AtlasSearchConfig.get_aggregation_pipeline(
            query_vector=[0.0] * 1024, config=config
        )
        assert "score" in pipeline[1]["$project"]

    def test_limit_equals_top_k(self, config):
        config.top_k = 5
        pipeline = AtlasSearchConfig.get_aggregation_pipeline(
            query_vector=[0.0] * 1024, config=config
        )
        assert pipeline[0]["$vectorSearch"]["limit"] == 5

    def test_index_name_from_config(self, config):
        config.vector_index_name = "custom_idx"
        pipeline = AtlasSearchConfig.get_aggregation_pipeline(
            query_vector=[0.0] * 1024, config=config
        )
        assert pipeline[0]["$vectorSearch"]["index"] == "custom_idx"

    def test_filters_added_when_provided(self, config):
        filters = {"metadata.jurisdiction": "EU"}
        pipeline = AtlasSearchConfig.get_aggregation_pipeline(
            query_vector=[0.0] * 1024, config=config, filters=filters
        )
        assert pipeline[0]["$vectorSearch"]["filter"] == filters

    def test_no_filter_key_when_filters_none(self, config):
        pipeline = AtlasSearchConfig.get_aggregation_pipeline(
            query_vector=[0.0] * 1024, config=config, filters=None
        )
        assert "filter" not in pipeline[0]["$vectorSearch"]

    def test_query_vector_is_embedded_in_pipeline(self, config):
        vec = [0.5] * 1024
        pipeline = AtlasSearchConfig.get_aggregation_pipeline(
            query_vector=vec, config=config
        )
        assert pipeline[0]["$vectorSearch"]["queryVector"] == vec
