# Operations Layer: System Monitoring

The application includes automated monitoring options to maintain pipeline availability and index stability.

## Monitoring Settings
* **`ENABLE_MONITORING`:** `true` (enables overall system trace telemetry).
* **`ENABLE_METRICS`:** `true` (reports performance and timing statistics).
* **`ENABLE_HEALTH_CHECKS`:** `true` (validates database connections and API endpoints regularly).

## Routine Checks
1. **Connectivity Audits:** Ping checks to MongoDB Atlas clusters and LLM API endpoints.
2. **Index Audits:** Confirms the Atlas Vector index is active and embedding configurations match the expected dimension footprints.
