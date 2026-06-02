# Storage Layer: Atlas Vector Search Execution

Vector searches are performed against MongoDB Atlas using the `$vectorSearch` stage in the aggregation pipeline.

## Aggregation Stage Breakdown
The pipeline query structure is as follows:

```javascript
[
  {
    "$vectorSearch": {
      "index": "vector_index",
      "path": "vector_embedding",
      "queryVector": [ /* 1024 float array */ ],
      "numCandidates": 100, // Pre-filtering candidate pool size
      "limit": 10,          // TOP_K candidates returned
      "filter": {           // Metadata pre-filtering
        "metadata.jurisdiction": "EU"
      }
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

## Retrieval Parameters
* **`numCandidates`:** The size of the HNSW candidate pool checked before returning top hits. (Default: `100`).
* **`limit`:** The absolute boundary (Top-K) of elements extracted for final scoring.
* **Vector Metrics:** Supports `cosine`, `dotProduct`, and `euclidean` calculations.
* **Quantization:** Option to optimize storage and memory footprint if supported by the Atlas tier.
