from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from src.core.config import AppConfig, load_config


def _minimal_config_json(tmp_path: Path, overrides: dict = None) -> Path:
    data = {
        "framework": "langchain",
        "loader_type": "pypdf",
        "document_loader": "PyPDFLoader",
        "splitting_technique": "recursive_character_semantic",
        "text_splitter": "RecursiveCharacterTextSplitter",
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "min_chunk_length": 200,
        "max_chunk_length": 1500,
        "embedding_provider": "voyage",
        "embedding_model": "voyage-law-2",
        "embedding_dimensions": 1024,
        "embedding_batch_size": 128,
        "vector_store": "mongodb_atlas",
        "collection_name": "document_chunks",
        "vector_index_name": "vector_index",
        "llm_provider": "gemini",
        "model_name": "gemini-1.5-flash",
        "temperature": 0.0,
        "max_output_tokens": 2000,
        "default_jurisdiction": "ALL",
        "default_document_type": "ALL",
        "environment": "development",
        "version": "1.0.0",
    }
    if overrides:
        data.update(overrides)
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(data), encoding="utf-8")
    return cfg_file


class TestLoadConfig:
    def test_loads_successfully_from_valid_json(self, tmp_path):
        cfg_file = _minimal_config_json(tmp_path)
        cfg = load_config(config_json_path=cfg_file, env_file_path=tmp_path / ".env")
        assert isinstance(cfg, AppConfig)

    def test_typed_fields_are_correct_types(self, tmp_path):
        cfg_file = _minimal_config_json(tmp_path)
        cfg = load_config(config_json_path=cfg_file, env_file_path=tmp_path / ".env")
        assert isinstance(cfg.chunk_size, int)
        assert isinstance(cfg.chunk_overlap, int)
        assert isinstance(cfg.min_chunk_length, int)
        assert isinstance(cfg.max_chunk_length, int)
        assert isinstance(cfg.embedding_dimensions, int)
        assert isinstance(cfg.embedding_batch_size, int)
        assert isinstance(cfg.temperature, float)
        assert isinstance(cfg.embedding_provider, str)
        assert isinstance(cfg.embedding_model, str)
        assert isinstance(cfg.version, str)

    def test_values_match_json(self, tmp_path):
        cfg_file = _minimal_config_json(tmp_path, {"chunk_size": 750, "chunk_overlap": 150})
        cfg = load_config(config_json_path=cfg_file, env_file_path=tmp_path / ".env")
        assert cfg.chunk_size == 750
        assert cfg.chunk_overlap == 150

    def test_defaults_applied_for_missing_optional_keys(self, tmp_path):
        cfg_file = tmp_path / "config.json"
        cfg_file.write_text('{"version": "2.0.0"}', encoding="utf-8")
        cfg = load_config(config_json_path=cfg_file, env_file_path=tmp_path / ".env")
        assert cfg.chunk_size == 1000
        assert cfg.chunk_overlap == 200
        assert cfg.embedding_provider == "voyage"

    def test_secrets_read_from_env_vars(self, tmp_path, monkeypatch):
        monkeypatch.setenv("VOYAGE_API_KEY", "test-voyage-key")
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
        monkeypatch.setenv("MONGODB_URI", "mongodb://localhost:27017")
        monkeypatch.setenv("MONGODB_DB_NAME", "lda_test")
        cfg_file = _minimal_config_json(tmp_path)
        cfg = load_config(config_json_path=cfg_file, env_file_path=tmp_path / ".env")
        assert cfg.voyage_api_key == "test-voyage-key"
        assert cfg.openai_api_key == "test-openai-key"
        assert cfg.mongodb_uri == "mongodb://localhost:27017"
        assert cfg.mongodb_db_name == "lda_test"

    def test_missing_config_json_raises_file_not_found(self, tmp_path):
        missing = tmp_path / "nonexistent.json"
        with pytest.raises(FileNotFoundError, match="config.json not found"):
            load_config(config_json_path=missing, env_file_path=tmp_path / ".env")

    def test_malformed_json_raises_value_error(self, tmp_path):
        bad_file = tmp_path / "config.json"
        bad_file.write_text("{ this is not valid json }", encoding="utf-8")
        with pytest.raises((ValueError, json.JSONDecodeError)):
            load_config(config_json_path=bad_file, env_file_path=tmp_path / ".env")

    def test_missing_env_file_is_silently_ignored(self, tmp_path):
        cfg_file = _minimal_config_json(tmp_path)
        cfg = load_config(
            config_json_path=cfg_file,
            env_file_path=tmp_path / "does_not_exist.env",
        )
        assert isinstance(cfg, AppConfig)

    def test_uses_project_config_json_by_default(self):
        cfg = load_config()
        assert isinstance(cfg, AppConfig)
        assert cfg.version == "1.0.0"

    def test_embedding_provider_is_voyage(self, tmp_path):
        cfg_file = _minimal_config_json(tmp_path)
        cfg = load_config(config_json_path=cfg_file, env_file_path=tmp_path / ".env")
        assert cfg.embedding_provider == "voyage"
        assert cfg.embedding_model == "voyage-law-2"
        assert cfg.embedding_dimensions == 1024

    def test_embedding_provider_override(self, tmp_path):
        cfg_file = _minimal_config_json(tmp_path, {
            "embedding_provider": "openai",
            "embedding_model": "text-embedding-3-small",
            "embedding_dimensions": 1536,
        })
        cfg = load_config(config_json_path=cfg_file, env_file_path=tmp_path / ".env")
        assert cfg.embedding_provider == "openai"
        assert cfg.embedding_model == "text-embedding-3-small"
        assert cfg.embedding_dimensions == 1536
