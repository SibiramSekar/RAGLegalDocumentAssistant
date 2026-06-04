# Phase 6: Operations Layer Implementation Notes

## Overview

The Operations subsystem provides centralized visibility into the Legal Document Assistant's runtime behaviour. It implements logging, monitoring, health checks, cost tracking, metrics collection, and deployment validation without modifying business logic.

All components are configuration-driven and can be independently enabled/disabled via `config/config.json`.

---

## Architecture

### Core Components

1. **Logging (`logging.py`)**
   - Centralised Python logging configuration
   - Conditional helpers for query, response, and error logging
   - Idempotent setup via `LDALogger.configure(config)`

2. **Health Checks (`health_checks.py`)**
   - `HealthChecker` runs structured checks on critical components
   - Returns JSON-serialisable status dict
   - Checks: MongoDB, retrieval readiness, generation readiness, configuration validity

3. **Monitoring (`monitoring.py`)**
   - `SystemMonitor` performs connectivity and index audits
   - Observes Atlas Vector index status and embedding dimensions
   - Returns `MonitoringReport` with `all_healthy` flag

4. **Metrics Collection (`metrics.py`)**
   - `MetricsCollector` tracks in-memory request counts, latencies, and error rates
   - Thread-safe with granular per-stage latency tracking
   - Returns `MetricsSummary` snapshot

5. **Cost Tracking (`cost_tracker.py`)**
   - `CostTracker` estimates API costs based on token counts
   - Provider-independent pricing lookup tables (Voyage, OpenAI, Anthropic, Gemini)
   - Separate tracking for embedding and LLM costs

6. **Deployment Validation (`deployment.py`)**
   - `DeploymentValidator` runs startup checks before serving requests
   - Validates environment, dependencies, credentials, configuration, database
   - Raises `DeploymentError` if critical checks fail

7. **Operations Repository (`repository.py`)**
   - `OperationsRepository` encapsulates MongoDB persistence for operational logs
   - Writes query, response, error, cost, metrics, health check, and monitoring logs
   - Provides querying interface for historical analysis

8. **Operations Service (`service.py`)**
   - `OperationsService` is the single entry point for all operational concerns
   - Orchestrates deployment validation, health checks, monitoring, metrics, and cost tracking
   - Provides request correlation via request IDs

---

## Configuration Flow

All operational behaviour is controlled via `config/config.json`:

```json
{
  "log_level": "INFO",
  "log_queries": true,
  "log_responses": true,
  "log_errors": true,
  "enable_monitoring": true,
  "enable_metrics": true,
  "enable_health_checks": true,
  "track_embedding_costs": true,
  "track_llm_costs": true,
  "track_total_costs": true,
  "environment": "development",
  "default_top_k": 10,
  "default_jurisdiction": "ALL",
  "default_document_type": "ALL"
}
```

When a feature is disabled (e.g., `enable_metrics: false`), all recording calls become no-ops with zero overhead.

---

## Logging Architecture

### Implementation

The `LDALogger` class configures Python's standard `logging` module once at startup:

```python
from src.operations.logging import LDALogger
from src.core.config import load_config

config = load_config()
LDALogger.configure(config)

logger = logging.getLogger(__name__)
logger.info("Application started")
```

### Log Storage

Operational events are stored in MongoDB `logs` collection:

- **Query logs**: User input for analysis
- **Response logs**: LLM outputs (configurable preview length)
- **Error logs**: Exceptions with context and error type
- **Operation logs**: Deployment validation, health checks, costs
- **Cost logs**: API call costs (provider, model, tokens, USD)
- **Metrics logs**: Latency and request statistics
- **Health check logs**: Component status snapshots
- **Monitoring logs**: Connectivity and index audit results

### Conditional Logging

The `LDALogger` helper methods respect configuration flags:

```python
LDALogger.log_query(logger, query, config)           # Respects config.log_queries
LDALogger.log_response(logger, response, config)     # Respects config.log_responses
LDALogger.log_error(logger, error, context, config)  # Respects config.log_errors
```

---

## Monitoring Architecture

### Connectivity Audits

`SystemMonitor.check_mongodb_connectivity()`:
- Calls `MongoDBClient.ping(config)`
- Returns `ConnectivityResult` with target, reachable status, and optional error

### Index Audits

`SystemMonitor.check_vector_index()`:
- Lists search indexes on the chunks collection
- Verifies vector index exists, status is READY
- Confirms embedding dimensions match `config.embedding_dimensions`
- Returns `IndexAuditResult`

### Aggregation

`SystemMonitor.run_all()`:
- Executes all checks
- Returns `MonitoringReport` with combined results and `all_healthy` flag
- Logs results and warnings

---

## Health Check Architecture

### Check Types

1. **Configuration Check**
   - Validates MONGODB_URI and MONGODB_DB_NAME are set
   - Validates embedding_dimensions > 0, top_k > 0

2. **MongoDB Check**
   - Pings MongoDB Atlas

3. **Retrieval Readiness Check**
   - Verifies embedding provider API key is configured

4. **Generation Readiness Check**
   - Verifies LLM provider API key is configured

### Output Format

```json
{
  "configuration": "healthy",
  "mongodb": "healthy",
  "retrieval": "healthy",
  "generation": "healthy",
  "overall": "healthy"
}
```

---

## Metrics Architecture

### Metrics Collected

1. **Request Count**: Global request counter
2. **Error Count**: Total errors and breakdown by type
3. **Latencies**: Per-stage (embedding, retrieval, generation, database)
   - Min, Max, Average, Total
4. **Error Rate**: errors / requests

### Thread Safety

`MetricsCollector` uses a lock to protect all mutable state. Recording calls are thread-safe.

### No-Op When Disabled

When `config.enable_metrics: false`, all recording calls return immediately without any overhead.

---

## Cost Tracking Architecture

### Pricing Tables

Hardcoded pricing for known providers:

- **Embedding**: Voyage, OpenAI, Cohere
- **LLM**: OpenAI, Anthropic, Gemini

Pricing is per-token based on 2024-2025 rates.

### Recording

```python
service.record_embedding_tokens("voyage", "voyage-law-2", 1000)
service.record_llm_tokens("openai", "gpt-4o", 1000, 500)  # input, output
```

Costs are estimated from token counts and stored in `CostSummary`:

```python
summary = service.get_cost_summary()
# summary.total_cost_usd, total_embedding_cost_usd, total_llm_cost_usd
# summary.embedding_token_count, llm_input_token_count, llm_output_token_count
```

### Unknown Providers

If a provider or model is not in the pricing table, it's recorded with zero cost and a warning is logged.

---

## Deployment Architecture

### Validation Steps

1. **Config Loaded**: Config object exists
2. **Environment Valid**: Must be "development" or "production"
3. **Required Deps**: pymongo, langchain, dotenv are importable
4. **Credentials Present**: All required API keys set for configured providers
5. **Configuration Consistency**: Values are semantically valid
6. **Database Connectivity**: MongoDB Atlas is reachable

### Startup Flow

```python
from src.operations.service import OperationsService
from src.core.config import load_config

config = load_config()
OperationsService.configure_logging(config)

service = OperationsService(config)

try:
    report = service.validate_deployment()
except DeploymentError as e:
    logger.error("Deployment validation failed: %s", e)
    sys.exit(1)

# Now safe to start accepting requests
```

If any critical check fails, `DeploymentError` is raised and the application should exit.

---

## Request Correlation

### Request Lifecycle

```python
service.start_request()  # Generate request_id

# During request handling:
service.record_embedding_latency(100)
service.record_retrieval_latency(50)
service.record_llm_tokens("openai", "gpt-4o", 1000, 500)

service.end_request()  # Write final metrics/costs to logs
```

The request ID is automatically included in all logs written during this window, enabling full audit trails for specific queries.

---

## Integration with Previous Phases

### Events Observed

Operations observes events from all previous phases without controlling them:

- **Ingestion**: Logs chunk counts, embedding latency
- **Storage**: Logs document persistence operations
- **Retrieval**: Logs retrieval latency, context assembly
- **Generation**: Logs LLM latency, token counts, response preview
- **Evaluation**: Logs evaluation metrics

### Non-Invasive Design

Operations subsystem:
- Never modifies business logic
- Never blocks request handling
- Never raises errors that affect application flow (except deployment validation)
- Recording functions are no-ops when disabled

---

## Operations Repository Schema

### Log Documents

All logs follow this base structure:

```python
{
    "_id": ObjectId,
    "event": str,  # "query", "response", "error", "operation", "cost", etc.
    "timestamp": datetime,
    "request_id": Optional[str],
    ...  # Event-specific fields
}
```

### Event Types

- `query`: User input
- `response`: LLM output
- `error`: Exception with type and context
- `operation`: Deployment, health check, general operations
- `cost`: API call cost breakdown
- `metrics`: Latency and request statistics
- `health_check`: Component status
- `monitoring`: Connectivity and index audit

---

## Testing Strategy

### Unit Tests

Each module has comprehensive tests covering:

- Configuration enabled/disabled paths
- Data recording and retrieval
- Error handling
- Thread safety (where applicable)
- Edge cases (empty data, unknown providers, invalid configs)

### Mock Usage

Tests use mocks for:
- MongoDB collection operations
- Network connectivity checks
- Environment validation

### Test Files

- `test_logging.py`: Logger configuration and conditional logging
- `test_health_checks.py`: Health check logic
- `test_monitoring.py`: Connectivity and index audits
- `test_metrics.py`: Metrics recording and aggregation
- `test_cost_tracker.py`: Cost estimation and tracking
- `test_deployment.py`: Validation checks
- `test_repository.py`: MongoDB persistence
- `test_service.py`: Service integration

---

## Usage Examples

### Basic Setup

```python
from src.core.config import load_config
from src.operations.service import OperationsService

config = load_config()
OperationsService.configure_logging(config)
service = OperationsService(config)

# Validate deployment
report = service.validate_deployment()
print(f"Deployment {report.environment} v{report.version}")
```

### During Request Handling

```python
request_id = service.start_request()

try:
    # Embedding phase
    start = time.time()
    embeddings = embedding_service.embed(query)
    service.record_embedding_latency((time.time() - start) * 1000)
    service.record_embedding_tokens("voyage", "voyage-law-2", token_count)
    
    # Retrieval phase
    start = time.time()
    results = retrieval_service.retrieve(embeddings)
    service.record_retrieval_latency((time.time() - start) * 1000)
    
    # Generation phase
    start = time.time()
    response = generation_service.generate(results)
    service.record_generation_latency((time.time() - start) * 1000)
    service.record_llm_tokens(
        config.llm_provider,
        config.model_name,
        input_tokens,
        output_tokens
    )
    
    return response

except Exception as e:
    service.record_error("generation")
    raise

finally:
    service.end_request()
```

### Monitoring and Reporting

```python
# Health check
health = service.health_check()
print(f"Overall: {health['overall']}")

# Monitoring
monitoring = service.run_monitoring()
print(f"All healthy: {monitoring.all_healthy}")

# Metrics
metrics = service.get_metrics_summary()
print(f"Requests: {metrics.request_count}")
print(f"Avg embedding latency: {metrics.embedding_latency.avg_ms}ms")
print(f"Error rate: {metrics.error_rate:.2%}")

# Costs
costs = service.get_cost_summary()
print(f"Total cost: ${costs.total_cost_usd:.6f}")
print(f"Embedding cost: ${costs.total_embedding_cost_usd:.6f}")
print(f"LLM cost: ${costs.total_llm_cost_usd:.6f}")
```

---

## Future Extension Points

1. **Additional Health Checks**
   - LLM API endpoint verification
   - Vector index performance checks
   - Document corpus statistics

2. **Enhanced Monitoring**
   - Periodic background health checks
   - Metric aggregation over time windows
   - Alert thresholds and notifications

3. **Additional Cost Providers**
   - Cohere LLM pricing
   - Local model cost estimation
   - Provider-specific token counting

4. **Observability Integration**
   - Prometheus metrics export
   - OpenTelemetry spans
   - Datadog/New Relic integration

5. **Reporting Dashboards**
   - SQL queries for historical analysis
   - Cost trends over time
   - Performance benchmarking

---

## Files

- `src/operations/logging.py` — Centralised logging configuration
- `src/operations/health_checks.py` — Structured health check implementations
- `src/operations/monitoring.py` — Connectivity and index audits
- `src/operations/metrics.py` — In-memory metrics collection
- `src/operations/cost_tracker.py` — API cost estimation
- `src/operations/deployment.py` — Startup validation
- `src/operations/repository.py` — MongoDB operations log persistence
- `src/operations/service.py` — Primary entry point
- `src/operations/__init__.py` — Public exports
- `src/tests/operations/test_*.py` — Comprehensive test suite

---

## Design Principles

1. **Configuration-Driven**: All features are controlled via external configuration
2. **Non-Invasive**: No impact on business logic or request handling
3. **Observable**: All operations are logged and traceable
4. **Extensible**: New checks, metrics, and providers can be added without refactoring
5. **Testable**: All components have clear boundaries and are independently testable
6. **Resilient**: Failures in operational subsystems don't break the application
7. **Provider-Agnostic**: Cost tracking and monitoring work with any provider combination
