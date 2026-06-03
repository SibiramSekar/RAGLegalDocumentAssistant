from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from src.core.config import AppConfig
from src.ingestion.pipeline import ChunkPayload, IngestionPipeline

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample.txt"


def _make_mock_embedder(dim: int = 1024) -> MagicMock:
    mock = MagicMock()
    mock.embed.side_effect = lambda chunks: [[0.0] * dim for _ in chunks]
    mock.embed_query.return_value = [0.0] * dim
    return mock


def _make_pipeline(config: AppConfig = None, **kwargs) -> IngestionPipeline:
    cfg = config or AppConfig()
    if "embedder" not in kwargs:
        kwargs["embedder"] = _make_mock_embedder(cfg.embedding_dimensions)
    return IngestionPipeline(config=cfg, **kwargs)


class TestChunkPayload:
    def test_to_dict_has_required_keys(self):
        payload = ChunkPayload(
            text="§ 1. Definitions",
            embedding=[0.1] * 1024,
            metadata={"source_file": "doc.pdf", "chunk_index": 0},
        )
        d = payload.to_dict()
        assert "text" in d
        assert "embedding" in d
        assert "metadata" in d

    def test_to_dict_text_matches(self):
        payload = ChunkPayload(text="hello", embedding=[0.0], metadata={})
        assert payload.to_dict()["text"] == "hello"

    def test_to_dict_embedding_matches(self):
        vec = [0.5, 0.3, 0.7]
        payload = ChunkPayload(text="x", embedding=vec, metadata={})
        assert payload.to_dict()["embedding"] == vec

    def test_to_dict_metadata_matches(self):
        meta = {"source_file": "contract.pdf", "chunk_index": 3}
        payload = ChunkPayload(text="x", embedding=[], metadata=meta)
        assert payload.to_dict()["metadata"] == meta


class TestIngestionPipelineRun:
    def test_run_on_sample_txt_returns_payloads(self):
        pipeline = _make_pipeline()
        payloads = pipeline.run(FIXTURE_PATH)
        assert isinstance(payloads, list)
        assert len(payloads) > 0

    def test_all_outputs_are_chunk_payloads(self):
        pipeline = _make_pipeline()
        payloads = pipeline.run(FIXTURE_PATH)
        for p in payloads:
            assert isinstance(p, ChunkPayload)

    def test_payloads_have_non_empty_text(self):
        pipeline = _make_pipeline()
        payloads = pipeline.run(FIXTURE_PATH)
        for p in payloads:
            assert p.text.strip() != ""

    def test_payloads_have_embeddings_of_correct_dimension(self):
        cfg = AppConfig()
        pipeline = _make_pipeline(config=cfg)
        payloads = pipeline.run(FIXTURE_PATH)
        for p in payloads:
            assert len(p.embedding) == cfg.embedding_dimensions

    def test_payloads_have_required_metadata_fields(self):
        pipeline = _make_pipeline()
        payloads = pipeline.run(FIXTURE_PATH)
        required = [
            "source_file", "page_number", "chunk_index", "chunk_offset",
            "jurisdiction", "document_type", "effective_date", "expiration_date",
            "tags", "ingestion_timestamp", "embedding_model", "embedding_provider",
        ]
        for p in payloads:
            for field in required:
                assert field in p.metadata

    def test_chunk_indices_are_sequential(self):
        pipeline = _make_pipeline()
        payloads = pipeline.run(FIXTURE_PATH)
        indices = [p.metadata["chunk_index"] for p in payloads]
        assert indices == list(range(len(payloads)))

    def test_run_passes_jurisdiction_to_metadata(self):
        pipeline = _make_pipeline()
        payloads = pipeline.run(FIXTURE_PATH, jurisdiction="Federal")
        for p in payloads:
            assert p.metadata["jurisdiction"] == "Federal"

    def test_run_passes_document_type_to_metadata(self):
        pipeline = _make_pipeline()
        payloads = pipeline.run(FIXTURE_PATH, document_type="Contract")
        for p in payloads:
            assert p.metadata["document_type"] == "Contract"

    def test_run_passes_tags_to_metadata(self):
        pipeline = _make_pipeline()
        payloads = pipeline.run(FIXTURE_PATH, tags=["employment", "nda"])
        for p in payloads:
            assert "employment" in p.metadata["tags"]

    def test_source_file_in_metadata(self):
        pipeline = _make_pipeline()
        payloads = pipeline.run(FIXTURE_PATH)
        for p in payloads:
            assert str(FIXTURE_PATH) in p.metadata["source_file"]

    def test_file_not_found_raises(self):
        pipeline = _make_pipeline()
        with pytest.raises(FileNotFoundError):
            pipeline.run("/nonexistent/path/document.txt")

    def test_to_dict_on_payloads_produces_mongodb_ready_docs(self):
        pipeline = _make_pipeline()
        payloads = pipeline.run(FIXTURE_PATH)
        for p in payloads:
            d = p.to_dict()
            assert isinstance(d["text"], str)
            assert isinstance(d["embedding"], list)
            assert isinstance(d["metadata"], dict)


class TestDependencyInjection:
    def test_mock_parser_is_called(self):
        mock_parser = MagicMock()
        mock_parser.parse_file.return_value = [
            Document(page_content="§ 1. Test clause for dependency injection.", metadata={"source": "test", "page": 0})
        ]
        pipeline = _make_pipeline(parser=mock_parser)
        payloads = pipeline.run(FIXTURE_PATH)
        mock_parser.parse_file.assert_called_once()

    def test_mock_cleaner_is_called(self):
        mock_cleaner = MagicMock()
        mock_cleaner.clean_documents.return_value = [
            Document(page_content="§ 2. Cleaned clause for injection test pass.", metadata={"source": "test", "page": 0})
        ]
        pipeline = _make_pipeline(cleaner=mock_cleaner)
        pipeline.run(FIXTURE_PATH)
        mock_cleaner.clean_documents.assert_called_once()

    def test_mock_embedder_is_called(self):
        cfg = AppConfig()
        mock_embedder = _make_mock_embedder(cfg.embedding_dimensions)
        pipeline = IngestionPipeline(config=cfg, embedder=mock_embedder)
        pipeline.run(FIXTURE_PATH)
        mock_embedder.embed.assert_called()

    def test_mock_splitter_stops_pipeline_gracefully(self):
        mock_splitter = MagicMock()
        mock_splitter.split.return_value = []
        pipeline = _make_pipeline(splitter=mock_splitter)
        payloads = pipeline.run(FIXTURE_PATH)
        assert payloads == []


class TestEdgeCases:
    def test_default_jurisdiction_applied_when_not_supplied(self):
        cfg = AppConfig(default_jurisdiction="ALL")
        pipeline = _make_pipeline(config=cfg)
        payloads = pipeline.run(FIXTURE_PATH)
        for p in payloads:
            assert p.metadata["jurisdiction"] == "ALL"

    def test_default_document_type_applied_when_not_supplied(self):
        cfg = AppConfig(default_document_type="ALL")
        pipeline = _make_pipeline(config=cfg)
        payloads = pipeline.run(FIXTURE_PATH)
        for p in payloads:
            assert p.metadata["document_type"] == "ALL"

    def test_pipeline_handles_multi_page_document(self):
        page_one = (
            "§ 1. Definitions. For the purposes of this Agreement the following terms and "
            "conditions shall have the meanings set forth below and shall apply to all "
            "provisions and clauses of this Agreement as duly executed by all parties "
            "named herein and their respective successors and permitted assigns."
        )
        page_two = (
            "§ 2. Obligations. The parties agree to comply with the following obligations "
            "as set forth herein and shall at all times comply with all applicable laws "
            "and regulations governing the subject matter of this Agreement including "
            "any amendments thereto that may be enacted during the term hereof."
        )
        mock_parser = MagicMock()
        mock_parser.parse_file.return_value = [
            Document(page_content=page_one, metadata={"source": "multi.pdf", "page": 0}),
            Document(page_content=page_two, metadata={"source": "multi.pdf", "page": 1}),
        ]
        pipeline = _make_pipeline(parser=mock_parser)
        payloads = pipeline.run("multi.pdf")
        assert len(payloads) >= 1
        assert all(isinstance(p, ChunkPayload) for p in payloads)
