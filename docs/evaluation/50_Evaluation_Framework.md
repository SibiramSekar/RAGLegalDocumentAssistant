# Evaluation: Evaluation Framework

To ensure consistent performance quality, the RAG pipeline is measured across several core metrics:

## Key Performance Indicators (KPIs)
* **Retrieval Accuracy (Precision/Recall):** How many of the retrieved top-k chunks contain actual answers to user queries.
* **Latency:** End-to-end execution time, split by embedding generation speed, Vector search query performance, and LLM text generation delays.
* **Token Usage:** Volumetric token tracking to assess API efficiency.
* **Response Quality (Faithfulness/Answer Relevance):** Evaluations of whether generated answers are strictly grounded in retrieved segments.
