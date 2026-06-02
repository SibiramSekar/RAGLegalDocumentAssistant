# Storage Layer: MongoDB Collection Schema

The data model stores generated vector embeddings inline within their corresponding text chunks rather than in a decoupled vector collection.

## Collections Schema

### `documents`
Stores metadata and global tracking parameters for loaded source materials:
```json
{
  "_id": "ObjectId",
  "filename": "string",
  "uploaded_at": "date",
  "status": "string",
  "global_metadata": {
    "jurisdiction": "string",
    "document_type": "string",
    "effective_date": "date"
  }
}
```

### `chunks`
The primary operational data model used by Atlas Vector Search:
```json
{
  "_id": "ObjectId",
  "parent_document_id": "ObjectId",
  "text_content": "string",
  "vector_embedding": "array[float] (size 1024)",
  "metadata": {
    "jurisdiction": "string",
    "document_type": "string",
    "section_name": "string",
    "page_number": "int"
  }
}
```

### `logs`
Maintains auditing history for diagnostic operations and query cost evaluations.
