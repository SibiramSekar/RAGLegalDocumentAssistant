# Storage Layer: Triggers & Sync Operations

MongoDB Atlas Triggers are deployed to automate pipeline updates and run sanitization audits on inlined records.

## Scheduled Atlas Triggers
* **Automated Index Refresher:** Ingestion functions are triggered when changes in the `documents` collections are detected, ensuring embeddings are refreshed and indexes stay up to date.
* **Health Sweeps:** Validates that chunks match required constraints (e.g. valid metadata, presence of a 1024-dimensional embedding, non-empty text content).

## Rechunking & Migration Routines
To accommodate configuration adjustments (e.g., swapping embedding providers, changing chunk sizes, or adjusting overlaps) without losing source tracking:
1. **Source Preservation:** Parent source files remain untouched in the `documents` collection.
2. **Re-embedding pipeline:** Programmatic triggers can drop the child records in the `chunks` collection and trigger ingestion re-runs using the updated configuration rules.
