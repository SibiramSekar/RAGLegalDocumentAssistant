# System Architecture: Legal Document Assistant (LDA)

## Overview
The Legal Document Assistant (LDA) is engineered around a tailored Retrieval-Augmented Generation (RAG) pipeline optimized for solo deployment. The architecture balances semantic precision with structural tracking across five core layers:

1. **Data Ingestion Layer:** Standardizes unstructured legal data into structured semantic vectors.
2. **Storage Layer:** Manages document references and chunk collections containing inlined vector embeddings.
3. **Retrieval Layer:** Processes search requests using semantic search, pre-filtering, and ranking selection.
4. **Generation Layer:** Integrates retrieved context with LLM endpoints under strict validation parameters.
5. **Monitoring & Maintenance Layer:** Ensures data synchronization and index validation.

---

## High-Level Architecture Flow

```text
User Query (My Situation / Scenario)
  │
  ▼
Query Embedding Generation (Voyage AI / Custom)
  │
  ▼
Vector Search (MongoDB Atlas Vector Search)
  │
  ▼
Document & Chunk Retrieval
  │
  ▼
Context Assembly (Grounded Rules & Citations)
  │
  ▼
LLM Generation (OpenAI / Anthropic)
  │
  ▼
Grounded Personal Response
```

---

## Technical Data Flow Diagrams

### Ingestion & Vector Appending Pipeline
```text
Local Document File Upload
  │
  ▼
Cleaning & Parsing
  │
  ▼
Granular Processing (Size, Overlap, Splitting Technique)
  │
  ▼
Metadata Parsing
  │
  ▼
Voyage AI Embedding Call
  │
  ▼
MongoDB Document Construction (Appending Embedding + Text Inline)
  │
  ▼
Atlas Vector Index Refresher (via Appended Element Triggers)
```

### Retrieval & Execution Pipeline
```text
My "What-If" Scenario Query
  │
  ▼
Query Embedding via Voyage AI
  │
  ▼
Atlas Vector Search (Scanned Across Inlined Document Embeddings)
  │
  ▼
Top-K Structural Text Extraction
  │
  ▼
System Prompt & Context Assembly
  │
  ▼
Foundation Model Processing (GPT / Claude)
  │
  ▼
Actionable Response + Direct Footnotes
```

---

## External Core Services

### MongoDB Atlas
* Primary database engine hosting the collection models.
* Directly handles Atlas Vector Search across embedded arrays.
* Executes automated maintenance tasks using native Atlas Triggers.

### Voyage AI
* Text mapping embedding generation.

### Foundation LLMs
* OpenAI (GPT-4o / Future variants)
* Anthropic (Claude models)
