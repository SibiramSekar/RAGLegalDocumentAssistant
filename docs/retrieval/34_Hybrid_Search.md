# Retrieval Layer: Hybrid Search Weighting

The LDA supports hybrid search, combining vector search with keyword/lexical matching.

## Weights Configuration
* **`ENABLE_VECTOR_SEARCH`:** `true` (enables semantic matching).
* **`ENABLE_KEYWORD_SEARCH`:** `true` (enables fallback keyword matches).
* **`VECTOR_WEIGHT`:** `0.8` (priority multiplier for semantic similarity matching).
* **`KEYWORD_WEIGHT`:** `0.2` (weight given to precise lexical occurrences).

## Intent
* Semantic matches ensure queries looking for "obligations" retrieve chunks mentioning "must" or "shall".
* Lexical matches ensure precise terms (like custom contract IDs or statute section codes) are matched accurately.
