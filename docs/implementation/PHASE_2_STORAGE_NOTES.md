# Phase 2 Storage Layer — Implementation Notes

## Overview

The Storage Layer is the second phase of the Legal Document Assistant (LDA) pipeline. Its
responsibility is to persist the outputs of the ingestion pipeline into MongoDB Atlas and to
provide a stable, clean API that future retrieval and generation phases consume. No MongoDB
primitives leak beyond this layer.

---

## File Reference

### `src/storage/__init__.py`
Re-exports the two symbols external callers need: `MongoDBClient` and `StorageService`.
Everything else in the package is an implementation detail.

### `src/storage/mongodb.py` — `MongoDBClient`
Manages the singleton `pymongo.MongoClient`. A module-level `_client` variable holds the
shared instance protected by a `threading.Lock`. Key methods:

| Method | Purpose |
|--------|---------|
| `get_client(config)` | Returns (or creates) the shared `MongoClient` |
| `get_database(config)` | Returns the configured database object |
| `ping(config)` | Health check — raises `ConnectionFailure` if unreachable |
| `close()` | Closes and resets the singleton; idempotent |

Connection parameters (`MONGODB_URI`, `MONGODB_DB_NAME`) are read exclusively from
`AppConfig`, which sources them from `config/.env` via `python-dotenv`.

### `src/storage/collections.py` — `CollectionManager`
Provides typed accessors for the three collections. All collection names come from config:

| Config Field | Default | Purpose |
|---|---|---|
| `documents_collection_name` | `"documents"` | Source document tracking |
| `chunks_collection_name` | `"chunks"` | Text + inlined vector embeddings |
| `logs_collection_name` | `"logs"` | Audit trail |

`initialise_all(db, config)` checks `list_collection_names()` before calling
`create_collection()`, making it safe to call at every startup.

### `src/storage/schema.py` — `DocumentRecord`, `ChunkRecord`, `LogRecord`
Typed Python dataclasses that map directly to the MongoDB collection schemas defined in
`docs/storage/20_MongoDB_Schema.md`.

**`DocumentRecord`** (→ `documents` collection):
```
filename | uploaded_at | status | global_metadata{jurisdiction, document_type, effective_date}
```

**`ChunkRecord`** (→ `chunks` collection — primary Vector Search target):
```
parent_document_id | text_content | vector_embedding | metadata{jurisdiction,
document_type, section_name, page_number, source_file, chunk_index, chunk_offset,
effective_date, expiration_date, tags, ingestion_timestamp, embedding_model, embedding_provider}
```

`ChunkRecord.from_chunk_payload(payload, parent_id, config)` is the bridge between the
ingestion `ChunkPayload` and the storage schema. It validates embedding dimensions against
`config.embedding_dimensions` before constructing the record — never a hardcoded number.

**`LogRecord`** (→ `logs` collection): Simple audit event with `event`, `document_id`,
`details`, and `timestamp`.

### `src/storage/indexes.py` — `IndexManager`
Creates and verifies MongoDB indexes. All methods check for existing indexes before creation
(idempotent). Three method groups:

- **`ensure_vector_index(chunks_col, config)`** — Creates the Atlas Vector Search index
  (HNSW, cosine similarity). On non-Atlas backends (e.g. `mongomock`, local MongoDB) the
  `OperationFailure` is caught and logged as a warning; the process continues normally.
- **`ensure_metadata_indexes(chunks_col)`** — Compound index on `metadata.jurisdiction +
  metadata.document_type` and a single-field index on `parent_document_id` for efficient
  chunk lookups by parent.
- **`ensure_document_indexes(documents_col)`** — Indexes on `filename`, `status`, and
  `uploaded_at` for document management queries.

### `src/storage/atlas_search.py` — `AtlasSearchConfig`
Produces configuration artefacts for Atlas Vector Search. Does **not** execute queries.

- **`get_vector_search_index_definition(config)`** — Returns the JSON definition dict
  (`name` + `definition.fields[]`) suitable for `create_search_index()` or the Atlas UI.
  `numDimensions` is always `config.embedding_dimensions`.
- **`get_aggregation_pipeline(query_vector, config, filters, num_candidates)`** — Returns
  the two-stage `[$vectorSearch, $project]` pipeline list that the retrieval phase will pass
  to `collection.aggregate()`. The structure matches `docs/storage/22_Atlas_Search.md`.

### `src/storage/triggers.py` — `TriggerManager`
Handles two concerns:

1. **Atlas Trigger specs** (`describe_index_refresher_trigger`, `describe_health_sweep_trigger`)
   — Return JSON dicts that describe how Atlas Triggers should be configured for automated
   index refreshing and health sweeps. Triggers cannot be deployed from Python without the
   Atlas Admin API, so these specs are emitted for manual deployment via Atlas UI or CLI.
   The `disabled` field respects `config.enable_atlas_triggers`.

2. **Programmatic sync** —
   - `rechunk_document(doc_id, documents_col, chunks_col)` — Deletes all chunks for a
     document and sets its status to `"pending_reingestion"`. The parent document record is
     preserved. Returns the count of deleted chunks. Caller is responsible for re-running
     ingestion and calling `store_document` again.
   - `validate_chunks_health(chunks_col, config)` — Scans every chunk and flags those with
     wrong embedding dimensions or empty `text_content`. Returns a list of invalid `ObjectId`s.

### `src/storage/repository.py` — `DocumentRepository`, `ChunkRepository`, `LogRepository`
Encapsulates all pymongo CRUD. No other module touches pymongo collections directly.

**`DocumentRepository`**: `save`, `get`, `update_status`, `delete`, `list_all`

**`ChunkRepository`**: `save_many` (bulk insert with dimension validation), `get_by_document`,
`delete_by_document`

**`LogRepository`**: `write` (append-only)

### `src/storage/service.py` — `StorageService`
The single public entry point for all storage operations. Future phases (`retrieval`,
`generation`) import and call `StorageService` only.

| Method | Purpose |
|--------|---------|
| `initialise()` | Creates collections + indexes at startup; idempotent |
| `health_check() → bool` | Returns True if MongoDB is reachable |
| `store_document(filename, payloads, ...)` | Full document + chunk persistence workflow |
| `get_document(doc_id)` | Retrieve document record by ObjectId |
| `delete_document(doc_id)` | Delete document record and all child chunks |
| `list_documents()` | Return all document records |
| `rechunk(doc_id) → int` | Drop chunks, reset status, return count |
| `validate_health() → List[ObjectId]` | Run health sweep, return invalid chunk ids |

---

## Data Flow

```
IngestionPipeline.run() → List[ChunkPayload]
        │
        ▼
StorageService.store_document(filename, payloads, ...)
        │
        ├─► DocumentRepository.save()
        │       └─► DocumentRecord.create() → dict → documents collection
        │
        ├─► ChunkRepository.save_many()
        │       └─► ChunkRecord.from_chunk_payload() (validates dim) → dict[]
        │               └─► bulk insert → chunks collection
        │
        ├─► DocumentRepository.update_status("indexed")
        │
        └─► LogRepository.write("store_document_success")
```

---

## MongoDB Schema Design

The schema stores embeddings **inline** within chunk documents rather than in a separate
vector table. This is the Atlas Vector Search requirement — the `$vectorSearch` aggregation
stage scans the `vector_embedding` field directly on each chunk document.

**Trade-off**: Larger individual documents but zero cross-collection joins during vector
search, which is critical for retrieval performance.

The `documents` collection stores only lightweight metadata. This separation allows:
- Dropping and re-ingesting all chunks without losing source document metadata.
- Efficient rechunking when embedding model or chunk size changes.

---

## Atlas Search Architecture

The `AtlasSearchConfig.get_aggregation_pipeline()` method returns the complete
`[$vectorSearch, $project]` pipeline. The retrieval phase will call:

```python
results = chunks_collection.aggregate(
    AtlasSearchConfig.get_aggregation_pipeline(
        query_vector=embedded_query,
        config=config,
        filters={"metadata.jurisdiction": "EU"},
    )
)
```

Pre-filtering on `metadata.jurisdiction` and `metadata.document_type` narrows the HNSW
candidate pool before nearest-neighbor scoring, improving both precision and speed.

---

## Index Strategy

| Index | Collection | Fields | Purpose |
|---|---|---|---|
| Atlas Vector Search (HNSW) | chunks | `vector_embedding` | Similarity search |
| Filter: jurisdiction | chunks | `metadata.jurisdiction` | Pre-filter |
| Filter: document_type | chunks | `metadata.document_type` | Pre-filter |
| Compound | chunks | `metadata.jurisdiction + metadata.document_type` | Regular queries |
| B-tree | chunks | `parent_document_id` | Chunk lookups by parent |
| B-tree | documents | `filename` | Document lookup by name |
| B-tree | documents | `status` | Status-based queries |
| B-tree desc | documents | `uploaded_at` | Chronological listing |

---

## Synchronisation Strategy

Re-embedding is a two-phase operation:

1. **`StorageService.rechunk(doc_id)`** — Drops all child chunks in `chunks` collection,
   sets `documents.status = "pending_reingestion"`. Source file path is preserved in the
   document record.
2. **Re-run ingestion** — Caller re-runs `IngestionPipeline.run(source_file)` with the new
   configuration and calls `StorageService.store_document()` again.

This design supports:
- Swapping embedding providers (`voyage` → `openai`) by changing `config.json` and rechunking.
- Changing chunk sizes/overlaps without losing source tracking.

Health sweeps (`StorageService.validate_health()`) catch any chunks that slipped through with
wrong dimensions or empty text, returning their ObjectIds for targeted remediation.

---

## Configuration Flow

```
config/.env          → MONGODB_URI, MONGODB_DB_NAME, API keys
config/config.json   → All other parameters (collection names, dimensions, index names)
        │
        ▼
src/core/config.py::load_config()
        │
        ▼
AppConfig dataclass  → consumed by all storage classes
```

No storage class reads `os.environ` directly. All values come through `AppConfig`.

---

## Integration with Ingestion

The ingestion pipeline's output type `ChunkPayload` is consumed directly by
`ChunkRecord.from_chunk_payload()`. The mapping is:

| `ChunkPayload` field | MongoDB `chunks` field |
|---|---|
| `text` | `text_content` |
| `embedding` | `vector_embedding` |
| `metadata["jurisdiction"]` | `metadata.jurisdiction` |
| `metadata["document_type"]` | `metadata.document_type` |
| `metadata["page_number"]` | `metadata.page_number` |
| `metadata["source_file"]` | `metadata.source_file` |
| `metadata["chunk_index"]` | `metadata.chunk_index` |
| `metadata["chunk_offset"]` | `metadata.chunk_offset` |
| `metadata["tags"]` | `metadata.tags` |
| `metadata["ingestion_timestamp"]` | `metadata.ingestion_timestamp` |
| `metadata["embedding_model"]` | `metadata.embedding_model` |
| `metadata["embedding_provider"]` | `metadata.embedding_provider` |

The `parent_document_id` (ObjectId) is assigned by `StorageService.store_document()` after
creating the parent document record.

---

## Future Extension Points

- **Retrieval phase**: Call `AtlasSearchConfig.get_aggregation_pipeline()` to build the
  search pipeline and pass it to `chunks_collection.aggregate()`.
- **Hybrid search**: Add a text-search stage alongside `$vectorSearch` using the existing
  `logs` collection infrastructure or an additional Atlas Search index on `text_content`.
- **Graph RAG**: Extend `DocumentRecord` with relationship fields; add a `relationships`
  collection managed through a new `RelationshipRepository`.
- **Multi-modal**: Add a `media_chunks` collection following the same schema pattern;
  `CollectionManager.initialise_all()` can be extended to include it.
- **Reranking**: The retrieval phase receives raw chunks from `aggregate()` and applies
  reranking before returning to generation — no storage layer changes required.
