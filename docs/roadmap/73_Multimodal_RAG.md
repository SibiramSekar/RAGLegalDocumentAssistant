# Roadmap: Multimodal Layout Parsing

Legal files often exist as scanned documents containing tables, signatures, and visual exhibits.

## Objectives
* **Feature Flag:** `ENABLE_MULTIMODAL_RAG=false`
* **Purpose:** Process scanned page images, diagrams, or flowcharts directly.
* **Pipeline Integration:** Use vision-capable parsing tools (e.g. Unstructured, Gemini Vision API, or GPT-4o Vision) to extract visual table structures and retain spatial correlation before chunk embedding generation.
