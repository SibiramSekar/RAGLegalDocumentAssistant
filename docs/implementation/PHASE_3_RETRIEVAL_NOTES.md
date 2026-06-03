# Phase 3 Retrieval Notes — Legal Document Assistant

Developer reference for the retrieval subsystem implemented in Phase 3.
All retrieval behaviour is driven by `config/config.json` and `config/.env`.
No retrieval logic is hardcoded.

---

## Table of Contents

1. [File Map](#file-map)
2. [Retrieval Workflow](#retrieval-workflow)
3. [Atlas Vector Search Architecture](#atlas-vector-search-architecture)
4. [Metadata Filtering Architecture](#metadata-filtering-architecture)
5. [Hybrid Search Architecture](#hybrid-search-architecture)
6. [Ranking Architecture](#ranking-architecture)
7. [Context Building Architecture](#context-building-architecture)
8. [Configuration Flow](#configuration-flow)
9. [Storage Integration](#storage-integration)
10. [Future Extension Points](#future-extension-points)

---

## File Map

| File | Class / Key Symbol | Purpose |
|---|---|---|
| `retrieval/__init__.py` | — | Package marker; re-exports `RetrievalService` |
| `retrieval/query_processor.py` | `QueryProcessor`, `ProcessedQuery` | Normalises the raw query string |
| `retrieval/embedder.py` | `QueryEmbedder`, `EmbeddingError` | Generates a single query vector via the configured provider |
| `retrieval/prefilter.py` | `PrefilterBuilder`, `QueryFilter` | Builds Atlas `filter` expressions from metadata parameters |
| `retrieval/atlas_vector_search.py` | `AtlasVectorSearchExecutor` | Executes `$vectorSearch` aggregation and returns `SearchResult` objects |
| `retrieval/scorer.py` | `SearchResult`, `normalize_scores`, `reciprocal_rank_fusion` | Shared data type; score normalisation; RRF fusion |
| `retrieval/hybrid_search.py` | `HybridSearchExecutor` | Routes to vector / keyword / hybrid paths; fuses with RRF |
| `retrieval/ranking.py` | `Ranker`, `RERANKER_REGISTRY` | Threshold filtering, descending sort, top-k cap, reranker hook |
| `retrieval/context_builder.py` | `ContextBuilder`, `ContextChunk`, `RetrievalContext`, `STRATEGY_REGISTRY` | Assembles the final context for the generation layer |
| `retrieval/repository.py` | `RetrievalRepository` | Read-only collection accessor; decouples retrieval from pymongo |
| `retrieval/service.py` | `RetrievalService`, `RetrievalError` | Single public entry point; orchestrates all pipeline steps |

---

## Retrieval Workflow

```text
User Query (raw string)
    │
    ▼
QueryProcessor.process()
    Strip whitespace, validate non-empty → ProcessedQuery
    │
    ▼
QueryEmbedder.embed()
    Call embed_query() on the configured provider → List[float]
    On failure → EmbeddingError → RetrievalService catches and sets query_vector=None
    │
    ▼
PrefilterBuilder.build()
    Read QueryFilter fields + AppConfig feature flags
    → Atlas filter dict (or None for full scan)
    │
    ▼
HybridSearchExecutor.search()
    ┌─────────────────────────────────┐
    │  enable_vector_search=True      │ → AtlasVectorSearchExecutor.search()
    │  enable_hybrid_search=True  +   │   → $vectorSearch aggregation
    │  enable_keyword_search=True     │ → _run_keyword_search()
    │                                 │   → $search aggregation
    │  Fuse with RRF                  │ → scorer.reciprocal_rank_fusion()
    └─────────────────────────────────┘
    → List[SearchResult]
    │
    ▼
Ranker.rank()
    Filter: score >= similarity_threshold
    Sort: descending
    Cap: top_k results
    Optional: reranker (if RERANKER_REGISTRY entry exists)
    → List[SearchResult]
    │
    ▼
ContextBuilder.build()
    Strategy: top_k_ranked (STRATEGY_REGISTRY["top_k_ranked"])
    Slice: max_context_chunks
    Budget: context_max_tokens (estimated at 4 chars/token)
    → RetrievalContext
    │
    ▼
RetrievalContext returned to generation layer
```

---

## Atlas Vector Search Architecture

### Pipeline Construction
`AtlasVectorSearchExecutor` delegates pipeline construction to `AtlasSearchConfig.get_aggregation_pipeline()` in `src/storage/atlas_search.py`. This reuses the exact same pipeline builder that was validated during Phase 2.

### Pipeline Stages
```json
[
  {
    "$vectorSearch": {
      "index": "<config.vector_index_name>",
      "path": "vector_embedding",
      "queryVector": [...],
      "numCandidates": 100,
      "limit": "<config.top_k>",
      "filter": { ... }   // only present when filters != None
    }
  },
  {
    "$project": {
      "text_content": 1,
      "metadata": 1,
      "score": { "$meta": "vectorSearchScore" }
    }
  }
]
```

### numCandidates
The HNSW candidate pool is set to `100` per `docs/retrieval/33_Context_Building.md`. This constant is defined once in `atlas_vector_search.py` as `_NUM_CANDIDATES`.

### Result Shape
Each document in the cursor is converted to a `SearchResult` (from `scorer.py`):
- `chunk_id`: string form of `_id`
- `text_content`: the stored chunk text
- `metadata`: the full metadata sub-document
- `score`: the `vectorSearchScore` returned by Atlas
- `source`: `"vector"`

---

## Metadata Filtering Architecture

### Feature Flags
Each filter dimension is guarded by an `AppConfig` boolean:

| Flag | Atlas Path | Condition |
|---|---|---|
| `enable_jurisdiction_filter` | `metadata.jurisdiction` | value not None and not "ALL" |
| `enable_document_type_filter` | `metadata.document_type` | value not None and not "ALL" |
| `enable_date_filter` | `metadata.effective_date` | at least one date bound set |
| `enable_tag_filter` | `metadata.tags` | list is non-empty |

### Sentinel Values
`"ALL"` (case-insensitive) is treated as "no filter" and excluded from the filter dict. This mirrors the `default_jurisdiction` and `default_document_type` sentinel pattern in `AppConfig`.

### Pre-filter vs Post-filter
For `$vectorSearch`: filters are passed as the `filter` key inside the stage (Atlas-native pre-filtering before HNSW traversal — zero extra latency).

For keyword `$search`: filters are applied as a `$match` stage inserted after `$search` (Atlas Search does not support inline pre-filters in the same syntax).

---

## Hybrid Search Architecture

### Decision Matrix
```
enable_vector_search=True  + enable_hybrid_search=True
    + enable_keyword_search=True  → vector + keyword → RRF fusion

enable_vector_search=True  + enable_hybrid_search=False  → vector only

enable_vector_search=False + enable_keyword_search=True  → keyword only

enable_vector_search=False + enable_keyword_search=False → empty list + warning
```

### Embedding Failure Resilience
When `QueryEmbedder.embed()` raises `EmbeddingError`, `RetrievalService` passes `query_vector=None` to `HybridSearchExecutor.search()`. The executor detects `query_vector is None` and skips the vector path, falling through to keyword-only search automatically.

### Score Fusion: Reciprocal Rank Fusion (RRF)
RRF score = `weight / (rank + k)` where `k=60` (standard literature default).

- `vector_weight = config.vector_weight` (default 0.8)
- `keyword_weight = config.keyword_weight` (default 0.2)

Results appearing in both lists receive contributions from both. Deduplication is by `chunk_id`. The merged result's `source` is set to `"hybrid"`.

### Keyword Search Index
The `_run_keyword_search()` method targets the `"default"` Atlas Search index (constant `_TEXT_SEARCH_INDEX` in `hybrid_search.py`). This is the default index Atlas creates automatically. If a custom text search index name is needed, `_TEXT_SEARCH_INDEX` should be promoted to a config field.

---

## Ranking Architecture

### Threshold Filter
Only results with `score >= config.similarity_threshold` are retained. Validated once at `Ranker.__init__()` time — invalid thresholds raise `ValueError` immediately, not on every call.

> **Note:** `docs/retrieval/32_Ranking_and_Scoring.md` documents `SIMILARITY_THRESHOLD = 0.75`, but `config/config.json` ships with `0.01`. The implementation always uses `config.similarity_threshold` — the config file is the authority.

### Reranker Extension Point
`RERANKER_REGISTRY` in `ranking.py` maps provider name strings to factory functions that return a `RerankerFn` (`Callable[[str, List[SearchResult]], List[SearchResult]]`).

To add a reranker:
1. Implement a factory function `_build_myreranker(config: AppConfig) -> RerankerFn`.
2. Register it: `RERANKER_REGISTRY["myprovider"] = _build_myreranker`.
3. Set `enable_reranking=true` and `reranker_provider="myprovider"` in `config.json`.

No changes to `Ranker`, `RetrievalService`, or any other module required.

---

## Context Building Architecture

### Strategy Registry
`STRATEGY_REGISTRY` maps strategy name strings to functions:
```python
STRATEGY_REGISTRY: Dict[str, Callable[[List[SearchResult], str, AppConfig], RetrievalContext]]
```

Adding a strategy: add an entry to `STRATEGY_REGISTRY`. No changes to `ContextBuilder` or callers.

### `top_k_ranked` Strategy (Phase 3)
1. Slice ranked results to `config.max_context_chunks`.
2. Walk through sliced results tracking token budget (`context_max_tokens`).
3. Estimate tokens as `len(text) // 4` (chars-per-token heuristic).
4. Stop adding chunks when budget would be exceeded.
5. Build `ContextChunk` objects from each accepted result.
6. Return `RetrievalContext` with `metadata.estimated_tokens`.

### Output Structures
```python
@dataclass
class ContextChunk:
    text: str                     # raw chunk text
    score: float                  # similarity score
    source_file: str
    section_name: Optional[str]
    page_number: int
    jurisdiction: str
    document_type: str
    chunk_index: int
    source: str                   # "vector" | "keyword" | "hybrid"

@dataclass
class RetrievalContext:
    query: str
    chunks: List[ContextChunk]
    total_chunks: int
    strategy: str
    metadata: Dict[str, Any]      # {"estimated_tokens": int}
```

---

## Configuration Flow

All configurable values flow through `AppConfig` (loaded by `src/core/config.py`):

```
config/config.json + config/.env
    → load_config() → AppConfig
    → RetrievalService(config)
        → QueryProcessor(config)
        → QueryEmbedder(config)          uses: embedding_provider, embedding_model, embedding_dimensions
        → PrefilterBuilder               uses: enable_*_filter flags
        → HybridSearchExecutor(config)   uses: enable_vector/keyword/hybrid_search, vector/keyword_weight, top_k
            → AtlasVectorSearchExecutor  uses: vector_index_name, top_k, embedding_dimensions
        → Ranker(config)                 uses: similarity_threshold, top_k, enable_reranking, reranker_*
        → ContextBuilder(config)         uses: context_builder_strategy, max_context_chunks, context_max_tokens
```

Nothing in the retrieval layer reads `os.environ` directly. All environment access happens in `load_config()`.

---

## Storage Integration

The retrieval layer consumes Phase 2 storage infrastructure:

| Storage Asset | Used By |
|---|---|
| `chunks` collection | `RetrievalRepository` → `AtlasVectorSearchExecutor`, `HybridSearchExecutor` |
| `vector_index` (Atlas Vector Search index) | `AtlasVectorSearchExecutor` via `$vectorSearch` stage |
| `default` (Atlas Search index) | `HybridSearchExecutor._run_keyword_search()` via `$search` stage |
| `AtlasSearchConfig.get_aggregation_pipeline()` | `AtlasVectorSearchExecutor` delegates to it |
| `CollectionManager.get_chunks_collection()` | `RetrievalRepository` |
| `MongoDBClient.get_database()` | `RetrievalService.__init__()` |

The retrieval layer **never writes** to MongoDB. All write operations remain in `src/storage/repository.py`.

---

## Future Extension Points

### Adding an Embedding Provider
1. Add a factory function to `PROVIDER_REGISTRY` in `src/ingestion/embedder.py`.
2. Set `embedding_provider` in `config.json`.
3. No changes to `QueryEmbedder` or any retrieval module.

### Adding a Reranker
1. Implement factory → `RERANKER_REGISTRY` in `src/retrieval/ranking.py`.
2. Set `enable_reranking=true`, `reranker_provider`, `reranker_model`, `reranker_top_n` in `config.json`.

### Adding a Context Assembly Strategy
1. Implement a function matching the `STRATEGY_REGISTRY` signature.
2. Register it in `STRATEGY_REGISTRY` in `src/retrieval/context_builder.py`.
3. Set `context_builder_strategy` in `config.json`.

### Configurable Text Search Index Name
Promote `_TEXT_SEARCH_INDEX` in `hybrid_search.py` to an `AppConfig` field and read it via config. No other changes required.

### Graph RAG / Agentic RAG
`config.enable_graph_rag` and `config.enable_agentic_rag` are already wired into `AppConfig`. `HybridSearchExecutor.search()` is the natural integration point — additional graph traversal or agentic loops would be inserted after the initial candidate retrieval.

### Query Rewriting
`QueryProcessor.process()` contains a guarded no-op for `enable_query_rewriting=True`. Implementing it requires:
1. A rewriter callable that takes `(text: str, config: AppConfig) → str`.
2. Invoking it inside `QueryProcessor.process()` when the flag is enabled.
