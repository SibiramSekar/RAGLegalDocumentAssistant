# Phase 5: Evaluation Subsystem — Developer Notes

## Overview

The evaluation subsystem measures retrieval quality, generation quality, and
system performance for the Legal Document Assistant RAG pipeline. It consumes
the **output** of the production retrieval and generation services — it never
duplicates pipeline logic.

All evaluation behaviour is configuration-driven via `config/config.json` and
`config/.env`. No metrics, baselines, thresholds, paths, or provider names are
hardcoded in any evaluation file.

---

## File-by-File Reference

### `src/evaluation/__init__.py`

Module entry point. Re-exports `EvaluationService` as the single public symbol
for callers who want the evaluation subsystem without importing internal modules.

---

### `src/evaluation/datasets.py`

**Purpose**: Dataset loading and configuration bounds validation.

#### `EvaluationEntry`
A single test case. Fields:
- `query` — required, the natural-language question.
- `expected_chunk_ids` — optional ground-truth chunk IDs for retrieval metrics.
- `expected_answer_keywords` — optional keywords the answer must contain.
- `metadata` — any extra fields from the raw JSON record.

#### `EvaluationDataset`
Container returned by `DatasetLoader.load()`. Holds the entry list, source path, and count.

#### `DatasetLoader`
Reads a JSON file from `config.evaluation_dataset_path`. Relative paths are
resolved against the project root. Validates that the file is a non-empty JSON
array and each entry has a non-blank `query` field.

Raises `DatasetLoadError` for all file and schema problems.

#### `DatasetValidator`
Implements the four configuration bound checks from
`docs/evaluation/52_Test_Datasets.md`:

| Check | Rule |
|---|---|
| `chunk_size` | `[200, 4000]` inclusive |
| `chunk_overlap` | `[0, 1000]` and `< chunk_size` |
| `similarity_threshold` | strictly inside `(0.0, 1.0)` (open interval) |
| `top_k` | `[1, 50]` inclusive |

Raises `ConfigValidationError` on the first failing check with a descriptive message.

---

### `src/evaluation/retrieval_metrics.py`

**Purpose**: Compute retrieval quality KPIs from `RetrievalContext` output.

#### `RetrievalMetrics`
Frozen dataclass holding:
- `precision` — fraction of retrieved chunks that are relevant.
- `recall` — fraction of relevant chunks retrieved.
- `hit_rate` — 1.0 if any relevant chunk appeared, else 0.0.

All three are `None` when no ground truth (`expected_chunk_ids`) is provided.

#### `RetrievalMetricsCalculator`
Stateless. Accepts a `RetrievalContext` and an optional list of ground-truth chunk IDs.
Uses `source_file` from each `ContextChunk` as the chunk identifier for matching.

**Integration**: Consumes `RetrievalContext` from `src/retrieval/context_builder.py`.
Contains no retrieval logic.

---

### `src/evaluation/generation_metrics.py`

**Purpose**: Compute generation quality KPIs from `GenerationResult` output.

#### `GenerationMetrics`
Frozen dataclass holding:
- `grounded` — `True` when `fallback_used=False` (no hallucination path taken).
- `guardrail_triggered` — passthrough from `GenerationResult`.
- `fallback_used` — passthrough from `GenerationResult`.
- `citations_present` — whether at least one citation was produced.
- `citation_count` — total citations in the result.
- `answer_relevance` — fraction of expected keywords found (case-insensitive).
  `None` when no keywords provided.

#### `GenerationMetricsCalculator`
Stateless. The grounding target defined in `51_Benchmarking.md` is 100% — zero
hallucinations. A `guardrail_triggered` response is classified as a grounded
refusal (the system correctly declined) rather than a hallucination.

**Integration**: Consumes `GenerationResult` from `src/generation/orchestrator.py`.
Contains no generation logic.

---

### `src/evaluation/benchmark.py`

**Purpose**: Latency measurement and baseline comparison.

#### `LatencyMeasurement`
Records a single pipeline stage timing: elapsed ms, target ms (from config), and pass/fail.

#### `BenchmarkResult`
Captures all timing data and grounding counts for one benchmark run. The
`config_snapshot` records the key configuration parameters so results are
reproducible across runs.

#### `BenchmarkRunner`
- `time_call(fn)` — a static utility that wraps any zero-argument callable and
  returns `(result, elapsed_ms)`. Used by `EvaluationFramework` to instrument
  each pipeline stage without duplicating timing logic.
- `build_result(...)` — assembles a `BenchmarkResult` from collected latency
  lists. Computes average per stage and compares against config-driven thresholds.

Baselines come from config:

| Config key | Default | Documented target |
|---|---|---|
| `benchmark_latency_embedding_ms` | 300 | < 300ms |
| `benchmark_latency_vector_ms` | 150 | < 150ms |
| `benchmark_latency_llm_ms` | 2500 | < 2.5s |
| `benchmark_grounding_accuracy` | 1.0 | 100% |

#### `BenchmarkComparator`
Accepts two `BenchmarkResult` objects and returns a list of `BenchmarkDelta`
objects — one per compared metric. Operates offline on already-computed results;
does not depend on config or the live pipeline. Used by `ReportGenerator` for
historical tracking.

---

### `src/evaluation/reports.py`

**Purpose**: Assemble structured reports from metric data. Separate from execution.

#### `AggregateStats`
Dataclass holding mean, min, max, and count for a set of float values.
`from_values([])` returns `None` fields (no data).

#### `EvaluationReport`
The complete report for a single run: config snapshot, per-query details,
retrieval summary, generation summary, benchmark result, and historical deltas.

#### `ReportGenerator`
- `generate(...)` — builds an `EvaluationReport` from metric lists. Calls
  `BenchmarkComparator` if a prior benchmark is provided.
- `to_dict(report)` — produces a JSON-serialisable dictionary for persistence.
- `to_text(report)` — produces a human-readable plain-text summary with
  PASS/FAIL indicators for each latency stage and historical delta arrows.

**Extension point**: `to_dict` / `to_text` can be joined by a `to_html` or
`to_junit_xml` method for CI/CD integration without touching any other module.

---

### `src/evaluation/repository.py`

**Purpose**: Persist and retrieve evaluation run data from the filesystem.

#### `EvaluationRepository`
Writes one JSON file per run to `config.evaluation_results_dir`. File names
are derived from the run ID (colons and spaces sanitised). The directory is
created on first write.

Key methods:
- `save(run_id, data)` — writes data to `{run_id}.json`. Returns the `Path`.
- `load_latest()` — loads the most recently written run. Returns `None` if empty.
- `load_all()` — loads all runs in chronological order.

**Replacement strategy**: Swapping to a database backend (MongoDB, SQLite, etc.)
requires only reimplementing this class. No other evaluation module touches the
storage mechanism.

---

### `src/evaluation/framework.py`

**Purpose**: Orchestrate per-query dataset execution.

#### `EvaluationFramework`
Iterates over `EvaluationDataset.entries` (up to `config.test_sample_size`) and
for each entry:

1. Calls `RetrievalService.retrieve(query)` via `BenchmarkRunner.time_call` to
   capture total retrieval time.
2. Extracts `embedding_ms` from `RetrievalContext.metadata` (set by the embedder
   if available) and derives `vector_ms` as `total_ms - embedding_ms`.
3. Calls `GenerationService.generate(query)` via `time_call` for LLM latency.
4. Computes `RetrievalMetrics` and `GenerationMetrics`.
5. Accumulates grounded/fallback/guardrail counts.

After the loop, delegates to `BenchmarkRunner.build_result`.

**Integration**: Accepts `RetrievalService` and `GenerationService` as constructor
arguments. Contains no retrieval or generation logic.

---

### `src/evaluation/service.py`

**Purpose**: Single public entry point for the evaluation subsystem.

#### `EvaluationRunSummary`
Return value of `EvaluationService.run()`: report object, text summary, and result file path.

#### `EvaluationService`
Coordinates in order:
1. `DatasetValidator.validate(config)` — fail fast on invalid configuration.
2. `DatasetLoader.load()` — load the dataset.
3. `EvaluationFramework.run(dataset)` — execute queries.
4. `EvaluationRepository.load_latest()` — load prior run for comparison.
5. `ReportGenerator.generate(...)` — assemble the report.
6. `EvaluationRepository.save(...)` — persist the result.

All six collaborators can be injected for testing (same constructor-injection
pattern as `RetrievalService` and `GenerationService`).

---

## Evaluation Architecture

```
EvaluationService
├── DatasetValidator      (config bound checks — fail fast)
├── DatasetLoader         (JSON → EvaluationDataset)
├── EvaluationFramework   (dataset iteration + timing)
│   ├── RetrievalService  (injected — no logic duplicated)
│   ├── GenerationService (injected — no logic duplicated)
│   ├── BenchmarkRunner   (time_call instrumentation)
│   ├── RetrievalMetricsCalculator
│   └── GenerationMetricsCalculator
├── EvaluationRepository  (load prior run)
├── ReportGenerator       (assemble report + deltas)
└── EvaluationRepository  (persist result)
```

---

## Benchmark Architecture

Baselines are stored in `AppConfig` and read from `config.json`:

```
config.json
  benchmark_latency_embedding_ms  →  BenchmarkRunner._build_latency_measurements
  benchmark_latency_vector_ms     →  BenchmarkRunner._build_latency_measurements
  benchmark_latency_llm_ms        →  BenchmarkRunner._build_latency_measurements
  benchmark_grounding_accuracy    →  BenchmarkRunner.build_result
```

`BenchmarkComparator` is completely stateless and config-independent — it can
compare any two `BenchmarkResult` objects offline.

---

## Dataset Architecture

Datasets are external JSON files:

```json
[
  {
    "query": "What are the termination clauses?",
    "expected_chunk_ids": ["contracts/doc1.pdf", "contracts/doc2.pdf"],
    "expected_answer_keywords": ["termination", "notice period"]
  }
]
```

The path comes from `config.evaluation_dataset_path`. Relative paths resolve
against the project root. The loader validates schema on every load — no silent
partial loads.

---

## Metric Architecture

All metrics are pure computations on existing outputs:

| Module | Input | Output |
|---|---|---|
| `retrieval_metrics.py` | `RetrievalContext` + ground-truth IDs | `RetrievalMetrics` |
| `generation_metrics.py` | `GenerationResult` + expected keywords | `GenerationMetrics` |
| `benchmark.py` | latency lists + grounding counts | `BenchmarkResult` |

No metric module calls the pipeline. No metric module knows about MongoDB or any LLM API.

---

## Reporting Architecture

Reports are decoupled from execution:

```
ReportGenerator.generate(retrieval_metrics, generation_metrics, benchmark, prior)
  → EvaluationReport

ReportGenerator.to_dict(report)   → JSON-serialisable dict (for persistence)
ReportGenerator.to_text(report)   → human-readable summary (for CI/CD logs)
```

---

## Configuration Flow

```
config/config.json + config/.env
         │
         ▼
  load_config() → AppConfig
         │
         ├── DatasetValidator   (chunk_size, chunk_overlap, similarity_threshold, top_k)
         ├── DatasetLoader      (evaluation_dataset_path)
         ├── EvaluationRepository (evaluation_results_dir)
         ├── BenchmarkRunner    (benchmark_latency_*, benchmark_grounding_accuracy)
         └── EvaluationFramework (test_sample_size)
```

---

## Retrieval Integration

`EvaluationFramework` calls `RetrievalService.retrieve(query)` — the same
production call the generation layer makes. It does not instantiate any lower-level
retrieval component (`QueryEmbedder`, `HybridSearchExecutor`, etc.).

Latency split: embedding vs. vector query latency is estimated from
`RetrievalContext.metadata.get("embedding_ms", 0.0)`. When the embedder does not
populate this field (e.g. keyword-only fallback), the full retrieval time is
attributed to the vector stage.

---

## Generation Integration

`EvaluationFramework` calls `GenerationService.generate(query)` — the same
production call used in normal operation. The `GenerationResult` carries all
necessary grounding signals (`fallback_used`, `guardrail_triggered`, `citations`).

---

## Historical Comparison Strategy

On every `EvaluationService.run()`:
1. `EvaluationRepository.load_latest()` reads the most recently written result.
2. The stored `benchmark` section is deserialised into a minimal `BenchmarkResult`.
3. `BenchmarkComparator.compare(prior, current)` computes `BenchmarkDelta` objects.
4. Deltas are embedded in the `EvaluationReport` and appear in both the JSON output
   and the text summary with directional arrows (`▲` improved, `▼` regressed).

---

## Future Extension Points

| Area | Extension |
|---|---|
| **Persistence** | Reimplement `EvaluationRepository` to write to MongoDB or a SQL DB |
| **Report formats** | Add `ReportGenerator.to_html()` / `to_junit_xml()` for CI/CD |
| **Metrics** | Add new calculator classes; inject into `EvaluationFramework` |
| **Dataset formats** | Add a `DatasetLoader.load_csv()` method |
| **Multi-run comparison** | Use `EvaluationRepository.load_all()` + `BenchmarkComparator` |
| **Async evaluation** | Replace `EvaluationFramework.run()` with an async variant |
| **Per-document evaluation** | Add `document_id` to `EvaluationEntry` and filter by it |
