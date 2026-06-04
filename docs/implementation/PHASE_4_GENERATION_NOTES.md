# Phase 4: Generation Subsystem — Implementation Notes

## Purpose

This document describes every file in `src/generation/`, the design decisions behind each class, and the complete data flow from a user query to a formatted, cited response.  A developer can understand the generation subsystem without reading every source file by using this document as the primary reference.

---

## File Reference

### `src/generation/__init__.py`

Public package surface.  Exports only `GenerationService` and `GenerationResult`.  All other classes are internal implementation details and should not be imported by callers outside this package.

---

### `src/generation/providers/base.py`

**Purpose:** Defines the vendor-agnostic contract every LLM provider must satisfy.

**Class: `BaseLLMProvider`**

Abstract base class with a single abstract method:

```python
def generate(self, prompt: str) -> str
```

The orchestrator depends only on this interface.  Swapping providers requires only a config change and a new concrete class; no orchestration code changes.

**Class: `LLMProviderError`**

A `RuntimeError` subclass raised by any provider implementation when an API call fails unrecoverably.  The orchestrator catches this to trigger the raw-chunk fallback.

---

### `src/generation/providers/gemini.py`

**Purpose:** Concrete Gemini provider wrapping `langchain_google_genai.ChatGoogleGenerativeAI`.

**Class: `GeminiProvider(BaseLLMProvider)`**

Reads model parameters exclusively from `AppConfig`:
- `config.model_name` → `model`
- `config.temperature` → `temperature`
- `config.max_output_tokens` → `max_output_tokens`
- `config.gemini_api_key` → `google_api_key`

Raises `LLMProviderError` wrapping any underlying exception.

---

### `src/generation/providers/openai.py`

**Purpose:** Concrete OpenAI provider wrapping `langchain_openai.ChatOpenAI`.

**Class: `OpenAIProvider(BaseLLMProvider)`**

Reads the same config fields as `GeminiProvider` (`openai_api_key` for authentication).  Raises `LLMProviderError` on failure.

---

### `src/generation/providers/factory.py`

**Purpose:** Maps config strings to provider classes; the only place new providers need to be registered.

**Class: `ProviderFactory`**

Contains a `_PROVIDER_REGISTRY` dict mapping provider names (e.g., `"gemini"`, `"openai"`) to fully-qualified class paths.  Uses `importlib` for lazy loading so unused providers do not import their SDK dependencies.

**Adding a new provider:**
1. Implement `BaseLLMProvider` in a new module.
2. Add an entry to `_PROVIDER_REGISTRY`.
3. No other files change.

---

### `src/generation/prompts.py`

**Purpose:** Centralises all prompt strings so they never scatter across the codebase.

**Dataclass: `LegalRAGPrompts`**

Immutable container holding:
- `system_prompt` — strict grounding instruction including the documented cannot-answer fallback phrase.
- `user_prompt_template` — LangChain `{variable}` format string combining system prompt, context block, and user question.

**`DEFAULT_PROMPTS`**

The single canonical prompt set for the LDA pipeline.  All text is derived from the grounding rules in `docs/generation/42_Guardrails.md` and the structure in `docs/generation/41_Prompt_Management.md`.

---

### `src/generation/prompt_manager.py`

**Purpose:** Assembles the final prompt string delivered to the LLM from the retrieval context.

**Class: `PromptManager`**

Wraps a `langchain.prompts.PromptTemplate` as documented in `docs/generation/41_Prompt_Management.md`.

**`assemble(context: RetrievalContext) -> str`**

1. Formats each `ContextChunk` with a numbered header showing source file, section, and page number.
2. Joins chunks with a `---` separator.
3. Fills the template with `system_prompt`, `context`, and `question`.

Empty contexts produce the placeholder `(No context available)` so the prompt remains structurally valid even when guardrails are bypassed in tests.

---

### `src/generation/guardrails.py`

**Purpose:** Pre-generation safety checks preventing hallucinations and surfacing structural problems early.

**Dataclass: `GuardrailResult`**

Frozen dataclass with:
- `passed: bool`
- `reason: str` — human-readable explanation when `passed=False`.

**Class: `GuardrailValidator`**

`validate(query, context) -> GuardrailResult` runs all checks in sequence, short-circuiting on the first failure.

| Check | Trigger | Documentation Source |
|---|---|---|
| `_check_query_not_empty` | `query` is blank | Standard pre-condition |
| `_check_context_present` | `context.total_chunks == 0` | `docs/generation/42_Guardrails.md` |

**`CANNOT_ANSWER_PHRASE`**

Module-level constant `"I cannot answer this query based on the provided library."` — the exact phrase specified in the documentation.  Used by both the guardrail path and the orchestrator fallback.

**Adding a new guardrail:**
1. Add a private `_check_*` method.
2. Call it from `validate()`.
3. No changes to callers.

---

### `src/generation/citations.py`

**Purpose:** Builds structured citation objects from retrieval chunk metadata.

**Dataclass: `CitationEntry`**

Fields:
- `chunk_index` — 1-based position in the context (matches numbered prompt).
- `document_name`, `section_name`, `page_number` — sourced from `ContextChunk`.
- `formatted` — rendered string, e.g. `[Source: EU_Data_Regulation.pdf, §Section 4(a), Page 12]`.

**Class: `CitationEngine`**

`build_citations(context) -> list[CitationEntry]`

Returns an empty list when `config.enable_citations` is `False`.  Otherwise produces one entry per chunk.  Individual field visibility is controlled by:

| Config Key | Controls |
|---|---|
| `enable_citations` | Master switch |
| `show_document_name` | Source filename |
| `show_section_name` | Section identifier (prefixed `§`) |
| `show_page_number` | Page offset |

The `_render` method produces the documented bracket format.

---

### `src/generation/formatter.py`

**Purpose:** Post-processes the raw LLM response; isolated from generation so it is independently testable.

**Class: `ResponseFormatter`**

`format(raw_response, citations) -> str`

1. Strips leading/trailing whitespace from the raw response.
2. If `config.enable_citations` and `citations` is non-empty, appends a `**Sources:**` markdown block.
3. Returns the final user-facing string.

The formatter never re-queries retrieval or re-runs generation.  It is a pure string transformation.

---

### `src/generation/repository.py`

**Purpose:** Data access layer for generation-specific persistence.

**Class: `GenerationRepository`**

`log_generation_event(query, response, provider, fallback_used, ...)` — writes a structured record to the MongoDB `logs` collection.  Respects `config.log_responses`; if `False`, the method is a no-op.  Logging failures are caught and warned, never raised, to ensure they do not disrupt the generation pipeline.

---

### `src/generation/orchestrator.py`

**Purpose:** Coordinates the full generation pipeline without embedding business logic.

**Dataclass: `GenerationResult`**

Fields:
- `answer: str` — final user-facing response.
- `citations: list[CitationEntry]` — structured citations.
- `context: RetrievalContext` — the retrieval output that grounded the answer.
- `fallback_used: bool` — `True` when LLM failed and raw chunks were returned.
- `guardrail_triggered: bool` — `True` when a guardrail check failed.
- `metadata: dict` — diagnostic information (guardrail reason, etc.).

**Class: `GenerationOrchestrator`**

`generate(query, query_filter) -> GenerationResult`

Pipeline steps:

```
1. RetrievalService.retrieve(query, query_filter)
2. GuardrailValidator.validate(query, context)
   → if failed: return cannot-answer response immediately
3. PromptManager.assemble(context)
4. BaseLLMProvider.generate(prompt)
   → if LLMProviderError: activate raw-chunk fallback
5. CitationEngine.build_citations(context)
6. ResponseFormatter.format(raw_response, citations)
7. Return GenerationResult
```

**`_call_provider_with_fallback`** — catches `LLMProviderError` and calls `_render_fallback` which serialises the raw chunks as a numbered plaintext list.  This implements the documented fail-over: *"the pipeline outputs the raw retrieved text chunks so the user can manually scan the source segments."*

---

### `src/generation/service.py`

**Purpose:** Single public entry point for the generation layer; mirrors `RetrievalService` in pattern.

**Class: `GenerationService`**

Accepts `AppConfig` and a `RetrievalService` instance (required; not constructed internally to avoid duplicating retrieval logic).  All other collaborators are built from config by default but can be injected for testing.

Exposes one public method: `generate(query, query_filter) -> GenerationResult`.

---

## Architecture Diagrams

### Provider Architecture

```
                ┌─────────────────┐
                │ ProviderFactory │
                │  .create(cfg)   │
                └────────┬────────┘
                         │ reads cfg.llm_provider
              ┌──────────┼──────────┐
              ▼          ▼          ▼
    ┌──────────────┐ ┌──────────┐  (future)
    │GeminiProvider│ │OpenAI    │  AnthropicProvider
    └──────┬───────┘ │Provider  │
           │         └────┬─────┘
           └──────┬────────┘
                  ▼
          BaseLLMProvider
          .generate(prompt) → str
```

### Prompt Architecture

```
LegalRAGPrompts (pure data)
        │
        ▼
 PromptManager
   .assemble(RetrievalContext)
        │
        ├── system_prompt (from LegalRAGPrompts)
        ├── context block (formatted ContextChunks)
        └── user question (from context.query)
        │
        ▼
   final prompt string → BaseLLMProvider.generate()
```

### Guardrail Architecture

```
GuardrailValidator.validate(query, context)
        │
        ├─ _check_query_not_empty()   → GuardrailResult(passed=False) ?
        └─ _check_context_present()  → GuardrailResult(passed=False) ?
        │
        ▼
GuardrailResult(passed=True|False, reason="")
```

### Citation Architecture

```
RetrievalContext.chunks  →  CitationEngine.build_citations()
                                   │
                            per ContextChunk:
                              document_name (if show_document_name)
                              §section_name (if show_section_name)
                              Page N        (if show_page_number)
                                   │
                            CitationEntry(formatted="[Source: ...]")
                                   │
                            ResponseFormatter._render_citations_block()
                                   │
                            appended to final answer
```

---

## Configuration Flow

All generation settings are declared in `config/config.json` and surfaced through `AppConfig`:

| Config Key | Used By | Effect |
|---|---|---|
| `llm_provider` | `ProviderFactory` | Selects provider class |
| `model_name` | Provider constructors | Model name passed to SDK |
| `temperature` | Provider constructors | Generation temperature |
| `max_output_tokens` | Provider constructors | Token limit |
| `enable_citations` | `CitationEngine`, `ResponseFormatter` | Master citation switch |
| `show_document_name` | `CitationEngine` | Include filename |
| `show_section_name` | `CitationEngine` | Include section (§) |
| `show_page_number` | `CitationEngine` | Include page |
| `response_format` | `ResponseFormatter` | Output format (markdown) |
| `log_queries` | `GenerationOrchestrator` | Log queries to logger |
| `log_responses` | `GenerationOrchestrator`, `GenerationRepository` | Log responses |
| `log_errors` | `GenerationOrchestrator` | Log LLM failures |

API keys are loaded exclusively from environment variables (never from `config.json`):

| Env Var | Config Field |
|---|---|
| `GEMINI_API_KEY` | `AppConfig.gemini_api_key` |
| `OPENAI_API_KEY` | `AppConfig.openai_api_key` |
| `ANTHROPIC_API_KEY` | `AppConfig.anthropic_api_key` |

---

## Retrieval Integration

The generation layer is a **consumer** of the retrieval layer.  It does not:

- Directly access MongoDB.
- Duplicate any embedding or search logic.
- Construct its own `RetrievalRepository`.

`GenerationService` requires a `RetrievalService` instance to be injected by the caller.  The orchestrator calls `RetrievalService.retrieve(query, query_filter)` and receives a `RetrievalContext`.  Every downstream generation step (prompt assembly, guardrails, citations, formatting) operates on this single context object.

---

## Failure Handling Strategy

| Failure | Handler | Outcome |
|---|---|---|
| Empty query | `GuardrailValidator` | Returns `CANNOT_ANSWER_PHRASE` immediately; `guardrail_triggered=True` |
| No context chunks | `GuardrailValidator` | Returns `CANNOT_ANSWER_PHRASE` immediately; `guardrail_triggered=True` |
| LLM provider error | `_call_provider_with_fallback` | Serialises raw chunks as plaintext; `fallback_used=True` |
| No chunks + LLM fails | `_render_fallback` | Returns `CANNOT_ANSWER_PHRASE` (no chunks to show) |
| MongoDB logging failure | `GenerationRepository` | Logged as warning; pipeline continues unaffected |

---

## Future Provider Extension Points

To add a new LLM provider (e.g., Anthropic, Ollama, Hugging Face):

1. Create `src/generation/providers/<name>.py` implementing `BaseLLMProvider`.
2. Add `"<name>": "src.generation.providers.<name>.<ClassName>"` to `_PROVIDER_REGISTRY` in `factory.py`.
3. Add the corresponding API key field to `AppConfig` and `load_config`.
4. Set `llm_provider = "<name>"` in `config.json`.

No changes to `orchestrator.py`, `service.py`, or any test outside the new provider's own test file.
