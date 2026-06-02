# Retrieval Layer: Context Assembly

Once vector search results are retrieved and filtered, they are compiled into the final prompt context for generation.

## Capacity Configuration Bounds
* **`TOP_K`:** `10` (Maximum raw matching candidates fetched from MongoDB).
* **`MAX_CONTEXT_CHUNKS`:** `8` (Maximum number of text chunks injected into the final LLM prompt context).
* **`numCandidates`:** `100` (Pre-filter HNSW search sample pool).
* **Validation Bounds:** `1 <= top_k <= 50`

## Context Assembly Strategy
1. Retrieve candidate chunks.
2. Filter chunks by `SIMILARITY_THRESHOLD`.
3. Sort candidate chunks by score.
4. Select the top-scoring chunks up to `MAX_CONTEXT_CHUNKS`.
5. Assemble chunks with structural headers, metadata, and citation placeholders.
