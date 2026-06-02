# Ingestion Layer: Metadata Extraction

To enable precise query routing and pre-filtering, every document chunk is tagged with structured context traits.

## Extracted Metadata Properties
* **Jurisdiction:** Identifies the geographic or legal authority (e.g., "EU", "Federal", "State").
* **Document Type:** Categorizes the text (e.g., "Contract", "Statute", "Internal Policy").
* **Effective/Expiration Date:** Slices operational relevance timelines.
* **Page Location & Chunk Offset:** Tracks parent document source origins.
* **Custom Tags:** Custom tags representing operational groups.

## Tooling & Extraction Strategy
Automatic metadata tagging can be performed using LLM-driven taggers like:
* `langchain_community.document_transformers.openai_functions.create_metadata_tagger`
* Powered by `ChatOpenAI` models to identify and format entities before database insertion.
