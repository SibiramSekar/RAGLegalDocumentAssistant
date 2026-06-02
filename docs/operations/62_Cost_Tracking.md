# Operations Layer: Cost & Token Tracking

Since the LDA pipeline interacts with third-party APIs (Voyage AI, OpenAI, Anthropic), tracking cost metrics is necessary to manage resource consumption.

## Trackers
* **`TRACK_EMBEDDING_COSTS`:** `true` (estimates Voyage AI embedding generation costs based on tokens processed).
* **`TRACK_LLM_COSTS`:** `true` (estimates OpenAI/Anthropic generation costs, splitting input context tokens from output completion tokens).
* **`TRACK_TOTAL_COSTS`:** `true` (aggregates overall infrastructure spend per session).

## Metric Persistence
Costs are calculated by parsing token counts returned in API metadata payloads and storing estimated values in the MongoDB `logs` collection alongside execution metadata.
