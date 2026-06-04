from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_JSON = Path(__file__).resolve().parents[2] / "config" / "config.json"
_DEFAULT_ENV_FILE = Path(__file__).resolve().parents[2] / "config" / ".env"


@dataclass
class AppConfig:
    framework: str = "langchain"
    loader_type: str = "pypdf"
    document_loader: str = "PyPDFLoader"
    splitting_technique: str = "recursive_character_semantic"
    text_splitter: str = "RecursiveCharacterTextSplitter"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    min_chunk_length: int = 200
    max_chunk_length: int = 1500
    embedding_provider: str = "voyage"
    embedding_model: str = "voyage-law-2"
    embedding_dimensions: int = 1024
    embedding_batch_size: int = 128
    vector_store: str = "mongodb_atlas"
    collection_name: str = "document_chunks"
    documents_collection_name: str = "documents"
    chunks_collection_name: str = "chunks"
    logs_collection_name: str = "logs"
    vector_index_name: str = "vector_index"
    retriever_type: str = "similarity"
    search_type: str = "similarity"
    top_k: int = 10
    max_context_chunks: int = 8
    similarity_threshold: float = 0.01
    enable_vector_search: bool = True
    enable_keyword_search: bool = True
    enable_hybrid_search: bool = True
    vector_weight: float = 0.8
    keyword_weight: float = 0.2
    enable_jurisdiction_filter: bool = True
    enable_document_type_filter: bool = True
    enable_date_filter: bool = True
    enable_tag_filter: bool = True
    enable_reranking: bool = False
    reranker_provider: Optional[str] = None
    reranker_model: Optional[str] = None
    reranker_top_n: int = 10
    enable_query_rewriting: bool = False
    query_rewrite_model: Optional[str] = None
    context_builder_strategy: str = "top_k_ranked"
    context_max_tokens: int = 12000
    llm_provider: str = "gemini"
    model_name: str = "gemini-1.5-flash"
    temperature: float = 0.0
    max_output_tokens: int = 2000
    chain_type: str = "stuff"
    enable_citations: bool = True
    show_document_name: bool = True
    show_section_name: bool = True
    show_page_number: bool = True
    response_format: str = "markdown"
    log_level: str = "INFO"
    log_queries: bool = True
    log_responses: bool = True
    log_errors: bool = True
    track_embedding_costs: bool = True
    track_llm_costs: bool = True
    track_total_costs: bool = True
    enable_monitoring: bool = True
    enable_metrics: bool = True
    enable_health_checks: bool = True
    enable_atlas_triggers: bool = True
    prepare_rechunking_routine: bool = True
    default_jurisdiction: str = "ALL"
    default_document_type: str = "ALL"
    default_top_k: int = 10
    enable_graph_rag: bool = False
    enable_agentic_rag: bool = False
    enable_multimodal_rag: bool = False
    graph_rag_provider: Optional[str] = None
    agent_framework: Optional[str] = None
    test_sample_size: int = 100
    benchmark_enabled: bool = True
    evaluation_dataset_path: str = "data/evaluation/dataset.json"
    evaluation_results_dir: str = "data/evaluation/results"
    benchmark_latency_embedding_ms: int = 300
    benchmark_latency_vector_ms: int = 150
    benchmark_latency_llm_ms: int = 2500
    benchmark_grounding_accuracy: float = 1.0
    benchmark_cost_query_batch_size: int = 100
    environment: str = "development"
    version: str = "1.0.0"
    voyage_api_key: Optional[str] = field(default=None, repr=False)
    openai_api_key: Optional[str] = field(default=None, repr=False)
    anthropic_api_key: Optional[str] = field(default=None, repr=False)
    gemini_api_key: Optional[str] = field(default=None, repr=False)
    cohere_api_key: Optional[str] = field(default=None, repr=False)
    mongodb_uri: Optional[str] = field(default=None, repr=False)
    mongodb_db_name: Optional[str] = field(default=None, repr=False)


def load_config(
    config_json_path: Optional[Path] = None,
    env_file_path: Optional[Path] = None,
) -> AppConfig:
    cfg_path = config_json_path or _DEFAULT_CONFIG_JSON
    env_path = env_file_path or _DEFAULT_ENV_FILE

    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
        logger.debug("Loaded environment from %s", env_path)
    else:
        logger.debug("No .env file found at %s — skipping", env_path)

    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found at: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw: dict = json.load(fh)

    try:
        cfg = AppConfig(
            framework=raw.get("framework", "langchain"),
            loader_type=raw.get("loader_type", "pypdf"),
            document_loader=raw.get("document_loader", "PyPDFLoader"),
            splitting_technique=raw.get("splitting_technique", "recursive_character_semantic"),
            text_splitter=raw.get("text_splitter", "RecursiveCharacterTextSplitter"),
            chunk_size=int(raw.get("chunk_size", 1000)),
            chunk_overlap=int(raw.get("chunk_overlap", 200)),
            min_chunk_length=int(raw.get("min_chunk_length", 200)),
            max_chunk_length=int(raw.get("max_chunk_length", 1500)),
            embedding_provider=raw.get("embedding_provider", "voyage"),
            embedding_model=raw.get("embedding_model", "voyage-law-2"),
            embedding_dimensions=int(raw.get("embedding_dimensions", 1024)),
            embedding_batch_size=int(raw.get("embedding_batch_size", 128)),
            vector_store=raw.get("vector_store", "mongodb_atlas"),
            collection_name=raw.get("collection_name", "document_chunks"),
            documents_collection_name=raw.get("documents_collection_name", "documents"),
            chunks_collection_name=raw.get("chunks_collection_name", "chunks"),
            logs_collection_name=raw.get("logs_collection_name", "logs"),
            vector_index_name=raw.get("vector_index_name", "vector_index"),
            retriever_type=raw.get("retriever_type", "similarity"),
            search_type=raw.get("search_type", "similarity"),
            top_k=int(raw.get("top_k", 10)),
            max_context_chunks=int(raw.get("max_context_chunks", 8)),
            similarity_threshold=float(raw.get("similarity_threshold", 0.01)),
            enable_vector_search=bool(raw.get("enable_vector_search", True)),
            enable_keyword_search=bool(raw.get("enable_keyword_search", True)),
            enable_hybrid_search=bool(raw.get("enable_hybrid_search", True)),
            vector_weight=float(raw.get("vector_weight", 0.8)),
            keyword_weight=float(raw.get("keyword_weight", 0.2)),
            enable_jurisdiction_filter=bool(raw.get("enable_jurisdiction_filter", True)),
            enable_document_type_filter=bool(raw.get("enable_document_type_filter", True)),
            enable_date_filter=bool(raw.get("enable_date_filter", True)),
            enable_tag_filter=bool(raw.get("enable_tag_filter", True)),
            enable_reranking=bool(raw.get("enable_reranking", False)),
            reranker_provider=raw.get("reranker_provider"),
            reranker_model=raw.get("reranker_model"),
            reranker_top_n=int(raw.get("reranker_top_n", 10)),
            enable_query_rewriting=bool(raw.get("enable_query_rewriting", False)),
            query_rewrite_model=raw.get("query_rewrite_model"),
            context_builder_strategy=raw.get("context_builder_strategy", "top_k_ranked"),
            context_max_tokens=int(raw.get("context_max_tokens", 12000)),
            llm_provider=raw.get("llm_provider", "gemini"),
            model_name=raw.get("model_name", "gemini-1.5-flash"),
            temperature=float(raw.get("temperature", 0.0)),
            max_output_tokens=int(raw.get("max_output_tokens", 2000)),
            chain_type=raw.get("chain_type", "stuff"),
            enable_citations=bool(raw.get("enable_citations", True)),
            show_document_name=bool(raw.get("show_document_name", True)),
            show_section_name=bool(raw.get("show_section_name", True)),
            show_page_number=bool(raw.get("show_page_number", True)),
            response_format=raw.get("response_format", "markdown"),
            log_level=raw.get("log_level", "INFO"),
            log_queries=bool(raw.get("log_queries", True)),
            log_responses=bool(raw.get("log_responses", True)),
            log_errors=bool(raw.get("log_errors", True)),
            track_embedding_costs=bool(raw.get("track_embedding_costs", True)),
            track_llm_costs=bool(raw.get("track_llm_costs", True)),
            track_total_costs=bool(raw.get("track_total_costs", True)),
            enable_monitoring=bool(raw.get("enable_monitoring", True)),
            enable_metrics=bool(raw.get("enable_metrics", True)),
            enable_health_checks=bool(raw.get("enable_health_checks", True)),
            enable_atlas_triggers=bool(raw.get("enable_atlas_triggers", True)),
            prepare_rechunking_routine=bool(raw.get("prepare_rechunking_routine", True)),
            default_jurisdiction=raw.get("default_jurisdiction", "ALL"),
            default_document_type=raw.get("default_document_type", "ALL"),
            default_top_k=int(raw.get("default_top_k", 10)),
            enable_graph_rag=bool(raw.get("enable_graph_rag", False)),
            enable_agentic_rag=bool(raw.get("enable_agentic_rag", False)),
            enable_multimodal_rag=bool(raw.get("enable_multimodal_rag", False)),
            graph_rag_provider=raw.get("graph_rag_provider"),
            agent_framework=raw.get("agent_framework"),
            test_sample_size=int(raw.get("test_sample_size", 100)),
            benchmark_enabled=bool(raw.get("benchmark_enabled", True)),
            evaluation_dataset_path=raw.get("evaluation_dataset_path", "data/evaluation/dataset.json"),
            evaluation_results_dir=raw.get("evaluation_results_dir", "data/evaluation/results"),
            benchmark_latency_embedding_ms=int(raw.get("benchmark_latency_embedding_ms", 300)),
            benchmark_latency_vector_ms=int(raw.get("benchmark_latency_vector_ms", 150)),
            benchmark_latency_llm_ms=int(raw.get("benchmark_latency_llm_ms", 2500)),
            benchmark_grounding_accuracy=float(raw.get("benchmark_grounding_accuracy", 1.0)),
            benchmark_cost_query_batch_size=int(raw.get("benchmark_cost_query_batch_size", 100)),
            environment=raw.get("environment", "development"),
            version=raw.get("version", "1.0.0"),
            voyage_api_key=os.getenv("VOYAGE_API_KEY"),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            cohere_api_key=os.getenv("COHERE_API_KEY"),
            mongodb_uri=os.getenv("MONGODB_URI"),
            mongodb_db_name=os.getenv("MONGODB_DB_NAME"),
        )
    except (TypeError, KeyError) as exc:
        raise ValueError(f"Invalid configuration value in config.json: {exc}") from exc

    logger.info(
        "Configuration loaded — provider=%s model=%s environment=%s",
        cfg.embedding_provider,
        cfg.embedding_model,
        cfg.environment,
    )
    return cfg
