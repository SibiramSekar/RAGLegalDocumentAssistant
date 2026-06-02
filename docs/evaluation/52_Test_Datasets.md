# Evaluation: Test Datasets & Validation Rules

Validations are executed against the configuration profile prior to starting new document processing.

## Validation Bounds Verification Tests

The test suite validates:
1. **Chunk size bounds:** Ensures configurations stay within `[200, 4000]` characters/tokens.
2. **Overlap size bounds:** Verifies that overlap value is within `[0, 1000]` and remains lower than total chunk size.
3. **Similarity limits:** Checks that `SIMILARITY_THRESHOLD` falls strictly inside `[0.0, 1.0]`.
4. **Top-K range:** Checks that target output bounds stay within `[1, 50]`.
