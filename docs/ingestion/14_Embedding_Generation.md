# Ingestion Layer: Embedding Generation

This component specifies how text chunks are mapped to high-dimensional semantic vector spaces.

## Core Provider & Model Config
* **Provider:** Voyage AI (or optional fallback providers like OpenAI, Cohere).
* **Model Selection:** `voyage-law-2` (highly optimized for parsing legal terminology).
* **Dimensionality:** `1024` dimensions (aligned with Voyage AI standard dimension footprint).

## Tooling
* **LangChain Integration:** Supported by embedding wrappers such as `OpenAIEmbeddings` or specialized voyage packages.
* **Caching & Validation:** The pipeline validates that generated embeddings match the database index dimensions (`1024` dimensions) and caches requests to minimize API network overhead.
