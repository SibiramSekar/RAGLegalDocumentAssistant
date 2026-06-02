# Retrieval Layer: Retrieval Pipeline Execution

This document details the operational execution sequence followed when a query is submitted to the system.

## Execution Sequence

```text
User Query
   │
   ▼
1. Query Submission: Natural language string describing the question or case situation.
   │
   ▼
2. Query Embedding: Map query via Voyage AI using identical model dimensions (1024).
   │
   ▼
3. Pre-filtering: Apply filters (e.g. Jurisdiction == "EU") to restrict search scope.
   │
   ▼
4. Vector Search: Run Atlas Vector Search against the `chunks` collection.
   │
   ▼
5. Ranking & Selection: Sort search output based on similarity and extract the Top-K.
```

## Resilience Configurations
* If the embedding generation fails, the retrieval engine issues alerts and falls back to a warning/diagnostics routine.
* If search fails entirely, the pipeline falls back to keyword-only search or returns the diagnostic status trace to the user.
