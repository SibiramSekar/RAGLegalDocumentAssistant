# Retrieval Layer: Query Prefiltering

Pre-filtering restricts the search vector comparison to documents that match specific structural metadata filters, preventing irrelevant chunks from introducing noise.

## Core Filtering Options
* **Jurisdiction Filter (`ENABLE_JURISDICTION_FILTER`):** Limits queries to target jurisdictions (e.g. EU, US Federal).
* **Document Type Filter (`ENABLE_DOCUMENT_TYPE_FILTER`):** Filters by doc type (e.g. Contract, Internal Policy, Statute).
* **Date Filter (`ENABLE_DATE_FILTER`):** Filters based on creation or effective/expiration dates.
* **Tag Filter (`ENABLE_TAG_FILTER`):** Targets tags representing custom operational categories.

## Performance Advantage
By utilizing MongoDB Atlas indexing, pre-filtering occurs prior to HNSW nearest-neighbor vector comparison calculations, reducing execution latency and improving search precision.
