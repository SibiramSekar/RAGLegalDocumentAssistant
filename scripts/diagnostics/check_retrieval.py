#!/usr/bin/env python3
"""Quick diagnostic for retrieval: checks MongoDB collections and sample chunk records.

Usage:
    python3 scripts/diagnostics/check_retrieval.py

This script uses the same AppConfig and MongoDB client as the application.
"""
from __future__ import annotations

import json
import sys
from pprint import pprint

from src.core.config import load_config
from src.storage.mongodb import MongoDBClient
from src.storage.atlas_search import AtlasSearchConfig


def main() -> None:
    cfg = load_config()
    db = MongoDBClient.get_database(cfg)

    docs_col = db[cfg.documents_collection_name]
    chunks_col = db[cfg.chunks_collection_name]

    try:
        docs_count = docs_col.count_documents({})
    except Exception as exc:
        print(f"Failed to count documents collection: {exc}")
        docs_count = None

    try:
        chunks_count = chunks_col.count_documents({})
    except Exception as exc:
        print(f"Failed to count chunks collection: {exc}")
        chunks_count = None

    print("Document count:", docs_count)
    print("Chunk count:", chunks_count)

    if chunks_count:
        print("\nSample chunk document (first):")
        sample = chunks_col.find_one({})
        if sample is None:
            print("No chunk document found despite non-zero count — unexpected.")
        else:
            # Show keys and vector metadata summary
            keys = list(sample.keys())
            print("Keys:", keys)
            vector = sample.get("vector_embedding")
            if vector is None:
                print("No 'vector_embedding' field present on sample chunk.")
            else:
                print("vector_embedding length:", len(vector))
            print("metadata keys:")
            pprint(sample.get("metadata"))

            # Run a sample vectorSearch aggregation using the sample vector
            vector = sample.get("vector_embedding")
            if vector and isinstance(vector, list):
                try:
                    pipeline = AtlasSearchConfig.get_aggregation_pipeline(
                        query_vector=vector,
                        config=cfg,
                        filters=None,
                        num_candidates=20,
                    )
                    print("\nRunning sample $vectorSearch aggregation (num_candidates=20)...")
                    results = list(chunks_col.aggregate(pipeline))
                    print(f"vectorSearch returned {len(results)} raw documents")
                    if results:
                        print("First result keys:")
                        pprint(list(results[0].keys()))
                except Exception as exc:
                    print("vectorSearch aggregation failed:", exc)

    # Try to list Atlas Search indexes (works on Atlas servers)
    try:
        resp = db.command("listSearchIndexes", cfg.chunks_collection_name)
        print("\nAtlas Search indexes:")
        pprint(resp)
    except Exception as exc:  # pragma: no cover - environment dependent
        print("\nCould not list Atlas Search indexes via 'listSearchIndexes' command:", exc)
        print("If you are using MongoDB Atlas, ensure a vector search index exists for the '", cfg.chunks_collection_name, "' collection.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Error running diagnostics:", e)
        sys.exit(2)
