"""Prompt assembly for the Legal RAG pipeline.

``PromptManager`` is the single component responsible for constructing
the final prompt string delivered to the LLM provider.  It combines:

  1. System prompt — strict grounding instructions.
  2. Context block — formatted text from retrieved chunks.
  3. User query — the raw question from the user.

Assembly follows the structure documented in
docs/generation/41_Prompt_Management.md using
``langchain.prompts.PromptTemplate``.
"""

from __future__ import annotations

import logging
from typing import List

from langchain_core.prompts import PromptTemplate

from src.retrieval.context_builder import ContextChunk, RetrievalContext
from src.generation.prompts import DEFAULT_PROMPTS, LegalRAGPrompts

logger = logging.getLogger(__name__)

_CHUNK_SEPARATOR = "\n---\n"


class PromptManager:
    """Assembles the final prompt delivered to the LLM.

    Args:
        prompts: Prompt template strings. Defaults to ``DEFAULT_PROMPTS``.
    """

    def __init__(self, prompts: LegalRAGPrompts = DEFAULT_PROMPTS) -> None:
        self._prompts = prompts
        self._template = PromptTemplate(
            input_variables=["system_prompt", "context", "question"],
            template=prompts.user_prompt_template,
        )

    def assemble(self, context: RetrievalContext) -> str:
        """Build the complete prompt from a ``RetrievalContext``.

        Args:
            context: Output of the retrieval layer containing chunks and the
                original query.

        Returns:
            The fully assembled prompt string ready for the LLM provider.
        """
        context_text = self._format_context(context.chunks)
        prompt = self._template.format(
            system_prompt=self._prompts.system_prompt,
            context=context_text,
            question=context.query,
        )
        logger.debug(
            "Prompt assembled: %d chars, %d context chunks",
            len(prompt),
            len(context.chunks),
        )
        return prompt

    @staticmethod
    def _format_context(chunks: List[ContextChunk]) -> str:
        """Render chunk text as a numbered context block.

        Each chunk is prefixed with its 1-based index so the LLM can
        reference individual segments when citing.
        """
        if not chunks:
            return "(No context available)"

        parts: List[str] = []
        for i, chunk in enumerate(chunks, start=1):
            header = f"[{i}] Source: {chunk.source_file}"
            if chunk.section_name:
                header += f" | Section: {chunk.section_name}"
            if chunk.page_number:
                header += f" | Page: {chunk.page_number}"
            parts.append(f"{header}\n{chunk.text}")

        return _CHUNK_SEPARATOR.join(parts)
