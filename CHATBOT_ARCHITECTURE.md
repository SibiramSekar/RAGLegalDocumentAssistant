# ChatGPT-Style RAG Chatbot - Technical Architecture

## 1. System Overview

This document describes the integration layer that exposes the existing RAG backend (`src/`) through a ChatGPT-style web interface.

**Key Principle:** Build a thin integration layer on top of existing services; do not duplicate RAG functionality.

---

## 2. Entry Points (Existing Backend Services)

### 2.1 Ingestion Pipeline

**Location:** `src/ingestion/pipeline.py`

**Service Class:** `IngestionPipeline`

```python
# Constructor
def __init__(config, parser=None, cleaner=None, splitter=None, metadata_builder=None, embedder=None)

# Main method
def run(file_path, jurisdiction=None, document_type=None, effective_date=None, expiration_date=None, tags=None) 
  → List[ChunkPayload]
```

**Purpose:** Processes a file from `documents/` directory through five stages:
1. Parse (PDF/TXT/DOCX)
2. Clean (remove noise)
3. Split (into chunks of ~1000 tokens)
4. Add metadata (document type, jurisdiction, tags)
5. Generate embeddings (via Voyage/OpenAI/Cohere)

**Output:** List of `ChunkPayload` objects (text, embedding, metadata) ready for storage.

---

### 2.2 Storage Service

**Location:** `src/storage/service.py`

**Service Class:** `StorageService`

```python
# Constructor
def __init__(config)

# Initialization
def initialise() → None  # Creates collections & indexes (idempotent)

# Document persistence
def store_document(filename, payloads, jurisdiction=None, document_type=None, effective_date=None) 
  → ObjectId

# Document listing
def list_documents(filter=None, limit=None) → List[Document]

# Document deletion
def delete_document(doc_id) → None

# Health check
def health_check() → bool
```

**Purpose:** Persists ingestion output to MongoDB Atlas and manages document lifecycle.

**Collections Used:**
- `documents` — document metadata (name, date, size, tag count)
- `chunks` — individual chunks with embeddings and metadata
- `logs` — operational logs

---

### 2.3 Retrieval Service

**Location:** `src/retrieval/service.py`

**Service Class:** `RetrievalService`

```python
# Constructor
def __init__(config, query_processor=None, query_embedder=None, search_executor=None, ranker=None, context_builder=None)

# Main method
def retrieve(query, query_filter=None, top_k=None) → RetrievalContext
```

**Purpose:** Executes the full retrieval pipeline:
1. Normalize & validate query
2. Generate query embedding
3. Construct filter (jurisdiction, document type, date range)
4. Hybrid search (vector + keyword via Atlas)
5. Rank results (threshold, sorting, optional reranking)
6. Assemble context from top-k chunks

**Output:** `RetrievalContext` containing:
- `context` — assembled text context from top chunks
- `chunks` — list of retrieved chunks with scores
- `context_tokens` — token count of assembled context
- `search_stats` — vector score, keyword score, etc.

---

### 2.4 Generation Service

**Location:** `src/generation/service.py`

**Service Class:** `GenerationService`

```python
# Constructor
def __init__(config, retrieval_service, provider=None, prompt_manager=None, guardrail_validator=None, citation_engine=None, formatter=None)

# Main method
def generate(query, query_filter=None) → GenerationResult
```

**Purpose:** Executes the full generation pipeline:
1. Call `RetrievalService.retrieve()` to fetch context
2. Validate context against guardrails
3. Assemble prompt (system + context + query)
4. Call LLM provider (Gemini/OpenAI)
5. Extract and structure citations
6. Format response

**Output:** `GenerationResult` containing:
- `answer` — the LLM-generated response string
- `citations` — list of `CitationEntry` (document, page, section, text snippet)
- `context` — the `RetrievalContext` from retrieval step
- `fallback_used` — True if LLM call failed (returns raw chunks)
- `guardrail_triggered` — True if pre-generation safety check failed

---

### 2.5 Operations Service

**Location:** `src/operations/service.py`

**Service Class:** `OperationsService`

```python
# Constructor
def __init__(config)

# Deployment validation
def validate_deployment() → DeploymentReport

# Health check
def health_check() → HealthReport

# Metrics
def get_metrics() → MetricsSummary

# Cost tracking
def get_cost_summary() → CostSummary

# Monitoring
def run_monitoring() → MonitoringReport
```

**Purpose:** Monitors system readiness, health, costs, and performance.

**Reports Available:**
- Deployment readiness (MongoDB, API keys, etc.)
- Component health (embedder, LLM, storage)
- Cost estimates and totals
- System metrics (uptime, request counts)

---

## 3. Data Flow Architecture

### 3.1 Document Ingestion Flow

```
User uploads file(s) from UI
         ↓
[Backend: Document Upload Handler]
         ↓
Copy file to documents/ folder
         ↓
Call: IngestionPipeline.run(file_path)
         ↓
Returns: List[ChunkPayload]
         ↓
Call: StorageService.store_document(filename, payloads)
         ↓
MongoDB: Persist document metadata & chunks
         ↓
UI: Show "Document uploaded successfully"
```

### 3.2 Chat Query Flow

```
User types message in chat UI
         ↓
[Backend: Chat Query Handler]
         ↓
Call: GenerationService.generate(query)
    ├─→ RetrievalService.retrieve(query)
    │   ├─→ Embed query (via Voyage/OpenAI/Cohere)
    │   ├─→ Search MongoDB Atlas (vector + keyword)
    │   ├─→ Rank results
    │   └─→ Return RetrievalContext
    ├─→ Validate context (guardrails)
    ├─→ Build prompt (system + context + query)
    ├─→ Call LLM (Gemini/OpenAI)
    ├─→ Extract citations
    └─→ Return GenerationResult
         ↓
UI: Display answer + citations
```

### 3.3 Debug Panel Flow

```
Inspect Retrieval:
  - Query embedding vector
  - Vector search results (with scores)
  - Prefilter constraints applied
  - Final ranked chunks
  - Context assembly details

Inspect Generation:
  - Full prompt sent to LLM
  - Model name and parameters
  - Token usage (if available from provider)
  - Time taken

Inspect Operations:
  - Cost estimates (embedding, LLM)
  - System health status
  - Request metrics
```

---

## 4. Configuration & Environment Variables

### 4.1 Required Environment Variables

| Variable | Purpose | Example |
|----------|---------|---------|
| `MONGODB_URI` | MongoDB Atlas connection string | `mongodb+srv://user:pass@cluster.mongodb.net/` |
| `MONGODB_DB_NAME` | Database name | `lda_chatbot` |
| `VOYAGE_API_KEY` | Voyage AI embeddings (if embedding_provider=voyage) | `pa-...` |
| `OPENAI_API_KEY` | OpenAI API key (if using gpt-4 or text-embedding-3) | `sk-...` |
| `GEMINI_API_KEY` | Google Gemini API key (if llm_provider=gemini) | `AIza...` |
| `COHERE_API_KEY` | Cohere API key (if using Cohere embeddings) | `...` |
| `ANTHROPIC_API_KEY` | Claude API key (optional; not yet implemented) | `sk-ant-...` |

### 4.2 Configuration File

**Location:** `config/config.json`

**Key Settings:**
```json
{
  "embedding_provider": "voyage",  // or "openai", "cohere"
  "embedding_model": "voyage-law-2",
  "embedding_dimensions": 1024,
  "llm_provider": "gemini",  // or "openai"
  "model_name": "gemini-1.5-flash",
  "chunk_size": 1000,
  "chunk_overlap": 200,
  "top_k": 10,
  "enable_vector_search": true,
  "enable_keyword_search": true,
  "enable_citations": true,
  "temperature": 0.0
}
```

### 4.3 Environment File

**Location:** `config/.env` (created at runtime with user credentials)

```env
MONGODB_URI=mongodb+srv://...
MONGODB_DB_NAME=lda_chatbot
VOYAGE_API_KEY=pa-...
GEMINI_API_KEY=AIza...
```

---

## 5. Backend API Endpoints (FastAPI)

### 5.1 Document Management

**POST `/api/documents/upload`**
- Accepts multipart form with file(s)
- Calls `IngestionPipeline.run()` on each file
- Calls `StorageService.store_document()` to persist
- Returns: `{document_id: str, filename: str, chunks: int, status: str}`

**GET `/api/documents`**
- Lists all uploaded documents
- Returns: `[{id: str, filename: str, chunks: int, uploaded_at: str, tags: [str]}]`

**DELETE `/api/documents/{doc_id}`**
- Removes document and associated chunks from MongoDB
- Returns: `{status: "deleted"}`

**POST `/api/documents/{doc_id}/re-ingest`**
- Re-runs ingestion on existing document (e.g., with new metadata)
- Returns: `{document_id: str, chunks: int, status: str}`

### 5.2 Chat / Generation

**POST `/api/chat`**
- Request: `{query: str, top_k?: int, filters?: {...}}`
- Calls `GenerationService.generate(query, filters)`
- Returns: `{answer: str, citations: [...], context: {...}, tokens_used: int, response_time_ms: int}`

**POST `/api/chat/stream`**
- Streaming endpoint for real-time response tokens (if LLM supports)
- Returns: Server-Sent Events (SSE) with answer chunks

### 5.3 Debug & Metrics

**GET `/api/debug/retrieval/{query_id}`**
- Returns detailed retrieval pipeline debug info
- Returns: `{query_embedding: [...], search_results: [...], ranked_chunks: [...], context_stats: {...}}`

**GET `/api/debug/generation/{response_id}`**
- Returns generation pipeline debug info
- Returns: `{prompt_used: str, tokens_used: {input: int, output: int}, model: str, time_ms: int}`

**GET `/api/health`**
- Calls `OperationsService.health_check()`
- Returns: `{mongodb: bool, embedding_api: bool, llm_api: bool, overall: bool, details: {...}}`

**GET `/api/status`**
- Calls `OperationsService.validate_deployment()`
- Returns: Full deployment report with all checks

**GET `/api/costs`**
- Calls `OperationsService.get_cost_summary()`
- Returns: `{total_cost_usd: float, embedding_cost: float, llm_cost: float, usage: {...}}`

---

## 6. Frontend UI Components

### 6.1 Layout

```
┌─────────────────────────────────────────────┐
│  ChatGPT-Style RAG Chatbot                  │
├──────────────┬──────────────────────────────┤
│              │                              │
│  Sidebar     │        Chat Area             │
│  ────────    │      ──────────              │
│              │                              │
│ • Upload     │  [System Status]             │
│ • Documents  │                              │
│ • Delete     │  [Conversation History]      │
│ • Re-ingest  │  ┌──────────────────────┐   │
│ • Status     │  │ User: "What is..."   │   │
│              │  │ Asst: "Based on the  │   │
│              │  │ retrieved documents, │   │
│              │  │ ..."                 │   │
│              │  │ [Sources: doc1.pdf]  │   │
│              │  └──────────────────────┘   │
│              │                              │
│ [Collapse]   │  ┌──────────────────────┐   │
│ Debug Panel  │  │ Input message...     │   │
│ ────────     │  │              [Send] │   │
│ Retrieval    │  └──────────────────────┘   │
│ Generation   │                              │
│ Operations   │                              │
│              │                              │
└──────────────┴──────────────────────────────┘
```

### 6.2 Sidebar Components

**Upload Section:**
- Drag-and-drop file upload area
- Supported: PDF, TXT, DOCX
- Optional metadata fields (jurisdiction, document type, tags)
- Upload progress bar

**Documents Section:**
- List of uploaded documents with:
  - Document name
  - Upload date
  - Chunk count
  - Delete button
  - Re-ingest button

**System Status:**
- Indicator: MongoDB ✓
- Indicator: Embedding API ✓
- Indicator: LLM API ✓
- Overall health status

### 6.3 Chat Area Components

**Message Display:**
- User message (right-aligned, light blue background)
- Assistant message (left-aligned, gray background)
- Timestamp for each message
- Sources/citations shown below assistant message
- Similarity scores (optional, in debug mode)

**Message Input:**
- Text input field
- Send button (disabled if APIs unhealthy)
- Character count

**Suggested Actions:**
- Quick prompts (e.g., "Summary", "Related topics")

### 6.4 Debug Panel

**Retrieval Section:**
- Query embedding (first 10 values, show "...")
- Vector search results (top 5 chunks with scores)
- Applied filters/constraints
- Final context token count

**Generation Section:**
- Prompt template used
- Exact prompt sent to model
- Model name and parameters
- Token usage (if available)
- Response time (ms)

**Operations Section:**
- Current session cost
- API call counts
- Cache hit/miss stats (if applicable)

---

## 7. Technology Stack

- **Backend:** FastAPI (Python)
- **Frontend:** HTML + CSS + vanilla JavaScript (or React/Svelte if preferred)
- **Document Storage:** Local `documents/` folder + MongoDB Atlas
- **Vector DB:** MongoDB Atlas Vector Search
- **Embedding:** Voyage AI (default) / OpenAI / Cohere
- **LLM:** Google Gemini (default) / OpenAI
- **API Communication:** REST (JSON)

---

## 8. Deployment Checklist

- [ ] Create `documents/` folder
- [ ] Set environment variables in `config/.env`
- [ ] Run `StorageService.initialise()` to create collections
- [ ] Start FastAPI server
- [ ] Test document upload
- [ ] Test chat query
- [ ] Verify citations are extracted
- [ ] Verify debug panel data
- [ ] Check costs are tracked correctly

---

## 9. Testing Workflow

1. **Upload Test Document**
   - Upload `test.pdf` with known content
   - Verify chunks appear in MongoDB

2. **Chat Query Test**
   - Ask question about uploaded document
   - Verify correct answer and citations

3. **Multi-document Test**
   - Upload multiple documents
   - Ask question requiring context from multiple sources
   - Verify citations span multiple documents

4. **Debug Panel Test**
   - Run query
   - Open debug panel
   - Verify retrieval and generation details match expected pipeline
