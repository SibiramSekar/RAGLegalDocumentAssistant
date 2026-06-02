# Generation Layer: Guardrails & Grounding

The LDA pipeline uses strict boundaries to prevent hallucinations and maintain factual safety.

## Grounding & Validation Protocols
* **Factual Grounding:** System instructions dictate that if the answer cannot be found in the provided context, the model must state: *"I cannot answer this query based on the provided library."*
* **Low Temperature:** `TEMPERATURE=0.0` is enforced to ensure deterministic output generation.

## Fail-over Protocols
* **Embedding/Search Failures:** The application reports a network error and falls back to raw text searching.
* **LLM API Failures:** If generation APIs timeout, the pipeline outputs the raw retrieved text chunks (`documents` and `chunks` references) to the interface so the user can manually scan the source segments.
