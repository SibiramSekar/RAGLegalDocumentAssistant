"""Prompt template definitions for the Legal RAG pipeline.

This module is pure data — no logic.  All prompt strings live here so
they are never scattered throughout the codebase.

The system prompt enforces the grounding rule documented in
docs/generation/42_Guardrails.md: if the answer is not in the context,
the model must respond with the documented fallback phrase.

The user prompt template follows the structure in
docs/generation/41_Prompt_Management.md: context block followed by
the user query.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LegalRAGPrompts:
    """Immutable container for the LDA prompt templates.

    Templates use LangChain ``{variable}`` syntax and are consumed by
    ``PromptManager``.
    """

    system_prompt: str
    user_prompt_template: str


# The single, canonical prompt set for the LDA pipeline.
DEFAULT_PROMPTS = LegalRAGPrompts(
    system_prompt=(
        "You are a legal research assistant. "
        "Answer questions strictly using the provided legal document context. "
        "Do not use any external knowledge, prior training data, or assumptions. "
        "If the answer cannot be found in the provided context, respond exactly with: "
        "'I cannot answer this query based on the provided library.' "
        "Be precise, factual, and cite your sources."
    ),
    user_prompt_template=(
        "SYSTEM INSTRUCTIONS:\n{system_prompt}\n\n"
        "LEGAL DOCUMENT CONTEXT:\n{context}\n\n"
        "USER QUERY:\n{question}\n\n"
        "ANSWER:"
    ),
)
