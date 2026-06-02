# Roadmap: Future Extensions

To prevent architectural friction as extensions are deployed, placeholders and hooks are defined in the configuration schema.

## Near-Term Features
* **Reranking (`ENABLE_RERANKING`):** Integrates cross-encoders to re-score the top matching vector slices, refining retrieval quality.
* **Query Rewriting (`ENABLE_QUERY_REWRITING`):** Leverages LLMs to expand or optimize short user situational scenarios before embedding lookup operations.
* **Lexical Fallback (BM25):** Seamless integration with MongoDB Atlas Search BM25 options for hybrid scoring refinements.
