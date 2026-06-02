# Storage Layer: Vector Indexes

To execute similarity searches on chunk embeddings, a MongoDB Atlas Vector Search index must be defined.

## Index Definition (HNSW)
The index runs on the `chunks` collection targeting the `vector_embedding` field.

### Configuration Template (JSON)
```json
{
  "fields": [
    {
      "type": "vector",
      "path": "vector_embedding",
      "numDimensions": 1024,
      "similarity": "cosine"
    },
    {
      "type": "filter",
      "path": "metadata.jurisdiction"
    },
    {
      "type": "filter",
      "path": "metadata.document_type"
    }
  ]
}
```

## Details
* **Similarity Metric:** Cosine similarity.
* **Algorithm:** Hierarchical Navigable Small World (HNSW).
* **Filters:** Fields defined as `filter` are used for pre-filtering operations prior to conducting nearest neighbor calculations.
