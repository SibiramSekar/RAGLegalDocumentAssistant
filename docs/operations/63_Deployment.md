# Operations Layer: Deployment Configurations

The LDA is optimized for single-user force-multiplier workspace environments.

## Deployment Scope
* **Environment:** `ENVIRONMENT=development` (supports transition to `production`).
* **Deployment Pattern:** Single-user local runtime with database hosting on MongoDB Atlas and external inference endpoints.

## Defaults Configuration
* **`DEFAULT_TOP_K`:** `10`
* **`DEFAULT_JURISDICTION`:** `ALL`
* **`DEFAULT_DOCUMENT_TYPE`:** `ALL`
