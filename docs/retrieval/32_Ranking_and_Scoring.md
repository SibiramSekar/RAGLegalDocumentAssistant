# Retrieval Layer: Ranking & Scoring

To guarantee that the retrieved context is relevant, similarity score cutoffs are enforced.

## Cosine Distance Cutoff
* **`SIMILARITY_THRESHOLD`:** `0.75`
* **Purpose:** This threshold strips search noise by filtering out retrieved chunks whose cosine similarity score falls below 0.75.

## Validation Bounds
* **Threshold bounds:** `0.0 <= similarity_threshold <= 1.0`
* **Score Sorting:** Results that meet the threshold are ordered in descending order of their similarity score prior to building the generation prompt context.
