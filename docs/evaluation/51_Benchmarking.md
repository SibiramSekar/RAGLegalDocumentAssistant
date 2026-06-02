# Evaluation: Benchmarking Baselines

Performance benchmarking ensures changes to configurations (chunk sizes, overlap, similarity metrics) do not degrade retrieval accuracy.

## Target Baselines
* **Target Latency:**
  * Embedding API Response: `< 300ms`
  * MongoDB Vector Query execution: `< 150ms`
  * LLM generation execution: `< 2.5s`
* **Grounding Accuracy Baseline:** `100%` (Zero hallucinations allowed; the system must choose to output empty/fallback response statements if context is insufficient).
* **Cost Efficiency Bounds:** Log total cost metrics per 100 queries to track API billing.
