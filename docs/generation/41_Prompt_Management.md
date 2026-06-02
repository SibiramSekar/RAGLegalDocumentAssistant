# Generation Layer: Prompt Management

Prompts are designed to constrain the LLM's completion to the provided context, preventing creative formatting and outside knowledge assumptions.

## Context Assembly Structure
The prompt template compiles:
1. **System Prompt (Strict instructions):** Directing the model to only use provided contexts.
2. **Context Block:** Filtered and ranked vector search chunks.
3. **User Query:** The situation or scenario submitted by the user.

## Tooling
* **Prompt Construction:** Managed using `langchain.prompts.PromptTemplate`.
* **Execution Chain:** Built as a runnable sequence:
  ```python
  rag_chain = (
      {"context": retriever, "question": RunnablePassThrough()}
      | prompt_template
      | llm_engine
      | StrOutputParser()
  )
  ```
