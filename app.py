"""
ChatGPT-Style RAG Chatbot Backend

FastAPI application that exposes the existing RAG system through REST endpoints.
Integrates with:
  - src/ingestion (document processing)
  - src/storage (MongoDB persistence)
  - src/retrieval (semantic search)
  - src/generation (LLM response generation)
  - src/operations (health checks, cost tracking)
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.core.config import AppConfig, load_config
from src.ingestion.pipeline import IngestionPipeline
from src.storage.service import StorageService
from src.retrieval.service import RetrievalService
from src.generation.service import GenerationService
from src.operations.service import OperationsService

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Logging & Configuration
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# Document storage location
DOCUMENTS_DIR = Path(__file__).parent / "documents"
DOCUMENTS_DIR.mkdir(exist_ok=True)

# Supported file extensions
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx"}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Pydantic Models (Request/Response DTOs)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class DocumentMetadata(BaseModel):
    """Metadata for document upload."""
    jurisdiction: Optional[str] = None
    document_type: Optional[str] = None
    effective_date: Optional[str] = None
    expiration_date: Optional[str] = None
    tags: Optional[List[str]] = None


class DocumentInfo(BaseModel):
    """Document information response."""
    document_id: str
    filename: str
    chunks: int
    uploaded_at: str
    file_size_bytes: int
    metadata: Optional[Dict[str, Any]] = None


class ChatRequest(BaseModel):
    """Chat query request."""
    query: str
    top_k: Optional[int] = None
    filters: Optional[Dict[str, Any]] = None


class CitationInfo(BaseModel):
    """Citation entry."""
    document_name: Optional[str] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    text: str


class ChatResponse(BaseModel):
    """Chat response with answer and citations."""
    answer: str
    citations: List[CitationInfo] = []
    sources: List[str] = []
    response_time_ms: float = 0.0
    tokens_used: Optional[int] = None
    fallback_used: bool = False


class UploadResponse(BaseModel):
    """File upload response."""
    filename: str
    document_id: str
    chunks: int
    status: str
    message: str


class HealthStatus(BaseModel):
    """Health check response."""
    mongodb: bool
    embedding_api: bool
    llm_api: bool
    overall: bool
    timestamp: str
    details: Dict[str, Any] = {}


class DeploymentStatus(BaseModel):
    """Deployment validation response."""
    ready: bool
    checks: Dict[str, bool]
    missing_credentials: List[str] = []
    warnings: List[str] = []
    timestamp: str


class CostInfo(BaseModel):
    """Cost tracking information."""
    session_embedding_cost_usd: float = 0.0
    session_llm_cost_usd: float = 0.0
    session_total_cost_usd: float = 0.0
    total_embedding_tokens: int = 0
    total_llm_tokens: int = 0


class RetrievalDebugInfo(BaseModel):
    """Debug information from retrieval pipeline."""
    query: str
    query_embedding_sample: Optional[List[float]] = None
    vector_search_results: List[Dict[str, Any]] = []
    final_context: str
    context_tokens: int
    timestamp: str


class GenerationDebugInfo(BaseModel):
    """Debug information from generation pipeline."""
    prompt_sent: str
    model: str
    parameters: Dict[str, Any] = {}
    tokens_used: Optional[int] = None
    response_time_ms: float = 0.0
    timestamp: str


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FastAPI Application Setup
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

app = FastAPI(
    title="RAG Chatbot API",
    description="ChatGPT-style interface for RAG system",
    version="1.0.0",
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Global Services (Initialized on Startup)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

config: Optional[AppConfig] = None
storage_service: Optional[StorageService] = None
retrieval_service: Optional[RetrievalService] = None
generation_service: Optional[GenerationService] = None
operations_service: Optional[OperationsService] = None
ingestion_pipeline: Optional[IngestionPipeline] = None

# Session-level cost tracking
session_costs: Dict[str, Any] = {
    "embedding_cost": 0.0,
    "llm_cost": 0.0,
    "embedding_tokens": 0,
    "llm_tokens": 0,
}


@app.on_event("startup")
async def startup_event():
    """Initialize services on application startup."""
    global config, storage_service, retrieval_service, generation_service, operations_service, ingestion_pipeline

    logger.info("Starting RAG Chatbot API...")

    try:
        # Load configuration
        config = load_config()
        logger.info("Configuration loaded successfully")

        # Initialize storage
        storage_service = StorageService(config)
        storage_service.initialise()
        logger.info("Storage service initialized")

        # Initialize retrieval
        retrieval_service = RetrievalService(config)
        logger.info("Retrieval service initialized")

        # Initialize generation
        generation_service = GenerationService(config, retrieval_service)
        logger.info("Generation service initialized")

        # Initialize operations
        operations_service = OperationsService(config)
        logger.info("Operations service initialized")

        # Initialize ingestion pipeline
        ingestion_pipeline = IngestionPipeline(config)
        logger.info("Ingestion pipeline initialized")

        # Run deployment validation
        deployment_report = operations_service.validate_deployment()
        logger.info(f"Deployment validation: {deployment_report}")

    except Exception as exc:
        logger.error(f"Startup failed: {exc}", exc_info=True)
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down RAG Chatbot API...")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Document Management Endpoints
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@app.post("/api/documents/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    jurisdiction: Optional[str] = None,
    document_type: Optional[str] = None,
    effective_date: Optional[str] = None,
    tags: Optional[str] = None,
):
    """Upload and ingest a document."""
    if not storage_service or not ingestion_pipeline:
        raise HTTPException(status_code=503, detail="Services not initialized")

    # Validate file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. Allowed: {ALLOWED_EXTENSIONS}",
        )

    try:
        # Save file to documents folder
        file_path = DOCUMENTS_DIR / file.filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        logger.info(f"Saved file: {file_path}")

        # Parse tags if provided
        tags_list = tags.split(",") if tags else None

        # Run ingestion pipeline
        logger.info(f"Starting ingestion for {file.filename}...")
        payloads = ingestion_pipeline.run(
            file_path=file_path,
            jurisdiction=jurisdiction,
            document_type=document_type,
            effective_date=effective_date,
            tags=tags_list,
        )

        if not payloads:
            raise HTTPException(
                status_code=400,
                detail=f"No chunks extracted from {file.filename}",
            )

        # Store in MongoDB
        doc_id = storage_service.store_document(
            filename=file.filename,
            payloads=payloads,
            jurisdiction=jurisdiction,
            document_type=document_type,
            effective_date=effective_date,
        )
        logger.info(f"Stored document {doc_id} with {len(payloads)} chunks")

        return UploadResponse(
            filename=file.filename,
            document_id=str(doc_id),
            chunks=len(payloads),
            status="success",
            message=f"Successfully ingested {file.filename} ({len(payloads)} chunks)",
        )

    except Exception as exc:
        logger.error(f"Upload failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(exc)}")
    finally:
        # Clean up uploaded temp file
        if file.file:
            file.file.close()


@app.get("/api/documents", response_model=List[DocumentInfo])
async def list_documents():
    """List all uploaded documents."""
    if not storage_service:
        raise HTTPException(status_code=503, detail="Services not initialized")

    try:
        docs = storage_service.list_documents()
        result = []
        for doc in docs:
            doc_dict = doc if isinstance(doc, dict) else doc.__dict__
            result.append(
                DocumentInfo(
                    document_id=str(doc_dict.get("_id", "")),
                    filename=doc_dict.get("filename", ""),
                    chunks=doc_dict.get("chunk_count", 0),
                    uploaded_at=doc_dict.get("ingestion_date", ""),
                    file_size_bytes=doc_dict.get("file_size_bytes", 0),
                    metadata=doc_dict.get("metadata", {}),
                )
            )
        return result
    except Exception as exc:
        logger.error(f"Failed to list documents: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document and its chunks."""
    if not storage_service:
        raise HTTPException(status_code=503, detail="Services not initialized")

    try:
        storage_service.delete_document(doc_id)
        return {"status": "deleted", "document_id": doc_id}
    except Exception as exc:
        logger.error(f"Failed to delete document: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Chat Endpoints
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process a chat query through the RAG pipeline."""
    if not generation_service or not operations_service:
        raise HTTPException(status_code=503, detail="Services not initialized")

    try:
        import time

        start_time = time.time()

        # Run generation pipeline (which internally calls retrieval)
        result = generation_service.generate(
            query=request.query,
            query_filter=request.filters,
        )

        response_time_ms = (time.time() - start_time) * 1000

        # Extract citations
        citations = []
        if result.citations:
            for cite in result.citations:
                citations.append(
                    CitationInfo(
                        document_name=getattr(cite, "document_name", None),
                        page_number=getattr(cite, "page_number", None),
                        section=getattr(cite, "section", None),
                        text=getattr(cite, "text", ""),
                    )
                )

        # Extract sources (unique document names)
        sources = set()
        if result.context and hasattr(result.context, "chunks"):
            for chunk in result.context.chunks:
                if hasattr(chunk, "metadata"):
                    doc_name = chunk.metadata.get("document_name", "Unknown")
                    sources.add(doc_name)

        return ChatResponse(
            answer=result.answer,
            citations=citations,
            sources=list(sources),
            response_time_ms=response_time_ms,
            fallback_used=result.fallback_used,
        )

    except Exception as exc:
        logger.error(f"Chat query failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query failed: {str(exc)}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Health & Status Endpoints
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@app.get("/api/health", response_model=HealthStatus)
async def health_check():
    """Check system health."""
    if not operations_service or not storage_service:
        return HealthStatus(
            mongodb=False,
            embedding_api=False,
            llm_api=False,
            overall=False,
            timestamp=datetime.utcnow().isoformat(),
            details={"error": "Services not initialized"},
        )

    try:
        health_report = operations_service.health_check()
        return HealthStatus(
            mongodb=health_report.mongodb_ok,
            embedding_api=health_report.embedding_provider_ok,
            llm_api=health_report.llm_provider_ok,
            overall=health_report.overall_ok,
            timestamp=datetime.utcnow().isoformat(),
            details=health_report.__dict__,
        )
    except Exception as exc:
        logger.error(f"Health check failed: {exc}")
        return HealthStatus(
            mongodb=False,
            embedding_api=False,
            llm_api=False,
            overall=False,
            timestamp=datetime.utcnow().isoformat(),
            details={"error": str(exc)},
        )


@app.get("/api/status", response_model=DeploymentStatus)
async def deployment_status():
    """Check deployment readiness."""
    if not operations_service:
        raise HTTPException(status_code=503, detail="Services not initialized")

    try:
        report = operations_service.validate_deployment()
        return DeploymentStatus(
            ready=report.is_ready,
            checks=report.checks,
            missing_credentials=report.missing_credentials,
            warnings=report.warnings,
            timestamp=datetime.utcnow().isoformat(),
        )
    except Exception as exc:
        logger.error(f"Status check failed: {exc}")
        return DeploymentStatus(
            ready=False,
            checks={},
            missing_credentials=[],
            warnings=[str(exc)],
            timestamp=datetime.utcnow().isoformat(),
        )


@app.get("/api/costs", response_model=CostInfo)
async def get_costs():
    """Get cost tracking information."""
    if not operations_service:
        raise HTTPException(status_code=503, detail="Services not initialized")

    try:
        cost_summary = operations_service.get_cost_summary()
        return CostInfo(
            session_embedding_cost_usd=getattr(
                cost_summary, "total_embedding_cost_usd", 0.0
            ),
            session_llm_cost_usd=getattr(cost_summary, "total_llm_cost_usd", 0.0),
            session_total_cost_usd=getattr(cost_summary, "total_cost_usd", 0.0),
            total_embedding_tokens=getattr(
                cost_summary, "embedding_token_count", 0
            ),
            total_llm_tokens=getattr(
                cost_summary,
                "llm_input_token_count",
                0,
            )
            + getattr(cost_summary, "llm_output_token_count", 0),
        )
    except Exception as exc:
        logger.error(f"Cost retrieval failed: {exc}")
        return CostInfo()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Debug Endpoints
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@app.post("/api/debug/query")
async def debug_query(request: ChatRequest):
    """Execute a query and return debug information."""
    if not retrieval_service:
        raise HTTPException(status_code=503, detail="Services not initialized")

    try:
        import time

        start_time = time.time()

        # Run retrieval
        retrieval_context = retrieval_service.retrieve(
            query=request.query,
            top_k=request.top_k or 10,
        )

        # Extract debug info
        vector_results = []
        if hasattr(retrieval_context, "chunks"):
            for i, chunk in enumerate(retrieval_context.chunks[:5]):
                vector_results.append(
                    {
                        "index": i,
                        "text": chunk.page_content[:200] if hasattr(chunk, "page_content") else str(chunk)[:200],
                        "score": getattr(chunk, "metadata", {}).get("score", 0.0),
                        "document": getattr(chunk, "metadata", {}).get("document_name", "Unknown"),
                    }
                )

        response_time_ms = (time.time() - start_time) * 1000

        return {
            "query": request.query,
            "vector_search_results": vector_results,
            "context_tokens": len(retrieval_context.context.split()),
            "response_time_ms": response_time_ms,
            "timestamp": datetime.utcnow().isoformat(),
        }

    except Exception as exc:
        logger.error(f"Debug query failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Root Endpoint
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@app.get("/")
async def root():
    """Redirect to UI."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/ui")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Static Files (Frontend UI)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/ui", StaticFiles(directory=str(static_dir), html=True), name="ui")
    logger.info(f"Static files mounted from {static_dir}")
else:
    logger.warning(f"Static directory not found at {static_dir}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
