# Ingestion Layer: Text Chunking

This component details how sanitized legal texts are split into granular semantic fragments optimized for vector retrieval.

## Strategy & Splitting Technique
* **Recursive Character Semantic Splitting:** Text is recursively split based on specific delimiters to preserve structural milestones. Delimiters are selected to match legal boundaries like section signs (`§`), headers, clauses, or paragraph breaks.
* **Tooling:** Implement using LangChain's `RecursiveCharacterTextSplitter`.

## Primary Configurations
The following default values are utilized in the LDA architecture:
* **`CHUNK_SIZE`:** `1000` characters or tokens (tuned for legal clauses).
* **`CHUNK_OVERLAP`:** `200` characters or tokens (preserves context transition boundaries).
* **`MIN_CHUNK_LENGTH`:** `200` characters (minimum boundary to ignore noise/empty clauses).
* **`MAX_CHUNK_LENGTH`:** `1500` characters (upper bound limit to avoid dilution).

## Programmatic Validation Guardrails
* **Size Validation:** `200 <= chunk_size <= 4000`
* **Overlap Validation:** `0 <= overlap <= 1000` (overlap must remain strictly lower than the chunk size).
