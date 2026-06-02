# Configuration Specification: Legal Document Assistant (LDA)

## Purpose
This document defines all configurable settings utilized by the Legal Document Assistant (LDA). By structuring these configuration rules independently of the core application code, we can adjust splitting parameters, filters, models, or prepare for future rechunking routines without breaking the core codebase.

---

## Configuration Categories

1. **Environment Variables:** MongoDB cluster credentials and third-party AI provider API keys.
2. **Ingestion & Advanced Chunking:** Granular splitting metrics (strategies, target size, sliding overlaps).
3. **Embedding & Indexes:** Target models and dimensionality signatures.
4. **Retrieval & Vector Search:** Target Candidate sizes (Top-K), context bounds, search filters, and hybrid search weights.
5. **Generation & Prompts:** LLM parameters, strictness bounds, and templates.
6. **Automation & Maintenance:** Settings for triggers, rechunking routines, and index optimization.
7. **Local Logs & Metrics:** Costs, tracing, and logging levels.

---

## Configuration Validation Rules

Whenever processing new documents or querying vector arrays, the ingestion scripts validate runtime metrics against these hard programmatic bounds:

* **Chunk Size Check:** `200 <= chunk_size <= 4000` (Characters/Tokens)
* **Overlap Check:** `0 <= overlap <= 1000` (Must remain lower than total Chunk Size)
* **Similarity Threshold:** `0.0 <= similarity_threshold <= 1.0`
* **Top K Cap:** `1 <= top_k <= 50`
