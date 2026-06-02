# Generation Layer: LLM Providers

This component defines integration details for foundation language model endpoints.

## Supported Providers
* **OpenAI (Default):** Models like `gpt-4o`.
* **Anthropic:** Models like `claude-3-5-sonnet`.
* **Gemini / Ollama / Hugging Face:** Local and API fallbacks.

## Configuration Parameters
* **`LLM_PROVIDER`:** `openai` (or `anthropic`).
* **`MODEL_NAME`:** `gpt-4o` (customizable to future versions).
* **`TEMPERATURE`:** `0.0` (zeroed out to ensure factual, deterministic response grounding).
* **`MAX_OUTPUT_TOKENS`:** `2000` (room for extensive legal analyses and citations).
