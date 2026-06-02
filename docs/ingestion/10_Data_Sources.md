# Ingestion Layer: Data Sources

This component is responsible for loading and parsing various input formats into standardized raw text layouts for processing.

## Supported Formats
* **File Types:** PDF, DOCX, TXT, HTML, JSON, Markdown.
* **Online Resources:** Web pages and API responses.
* **Database Sources:** Collections in MongoDB.

## Tooling & Implementation References
The primary ingestion toolkit relies on modular LangChain community document loaders:
* **PDF Loader:** `langchain_community.document_loaders.PyPDFLoader` is used to extract structural text layouts and page offsets from native PDF files.
* **Custom Loaders:** Abstractions can be written to ingest JSON files and scrape web targets as required by custom operational schemas.
