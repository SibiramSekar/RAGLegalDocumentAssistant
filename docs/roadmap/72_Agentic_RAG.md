# Roadmap: Agentic RAG Execution Loops

Agentic loops enable the system to perform iterative reasoning and search planning rather than running a single query retrieval step.

## Proposed Strategy
* **Feature Flag:** `ENABLE_AGENTIC_RAG=false`
* **Purpose:** Supports multi-step legal reasoning loops (e.g. self-correction, querying multiple documents sequentially, and compiling summary findings).
* **Framework:** Powered by LangGraph or custom multi-agent structures to execute multi-step research tasks.
